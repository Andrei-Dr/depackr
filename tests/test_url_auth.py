"""URL build/parse + auth header RTSP protocol tests (hermetic)."""
from __future__ import annotations

import hashlib

import pytest

from depackr import (
    build_basic_auth,
    build_digest_auth,
    build_rtsp_url,
    parse_digest_challenge,
    parse_rtsp_url,
)


class TestBuildRtspUrl:
    def test_plain_no_auth(self):
        assert build_rtsp_url("198.51.100.23") == "rtsp://198.51.100.23:554/"

    def test_custom_port_and_path(self):
        assert build_rtsp_url("198.51.100.23", 8554, "/live") == "rtsp://198.51.100.23:8554/live"

    def test_plain_creds(self):
        assert build_rtsp_url("h", 554, "/x", "admin", "password") == \
               "rtsp://admin:password@h:554/x"

    def test_special_char_password_encoded(self):
        """A password like `?*` MUST be percent-encoded as %3F%2A."""
        url = build_rtsp_url("198.51.100.23", 554, "/live1.sdp", "admin", "?*")
        assert url == "rtsp://admin:%3F%2A@198.51.100.23:554/live1.sdp"

    def test_at_sign_in_password(self):
        url = build_rtsp_url("h", 554, "/", "u", "a@b")
        assert "%40" in url

    def test_slash_in_password(self):
        url = build_rtsp_url("h", 554, "/", "u", "a/b")
        assert "%2F" in url

    def test_path_prefix_normalization(self):
        assert build_rtsp_url("h", 554, "live") == "rtsp://h:554/live"


class TestParseRtspUrl:
    def test_plain(self):
        r = parse_rtsp_url("rtsp://198.51.100.23:554/live")
        assert r == {"host": "198.51.100.23", "port": 554, "path": "/live",
                     "user": None, "passwd": None}

    def test_default_port_when_missing(self):
        assert parse_rtsp_url("rtsp://198.51.100.23/live")["port"] == 554

    def test_userinfo_properly_encoded(self):
        r = parse_rtsp_url("rtsp://admin:%3F%2A@198.51.100.23:554/live")
        assert r["user"] == "admin"
        assert r["passwd"] == "?*"

    def test_tolerates_unencoded_special_char_password(self):
        r = parse_rtsp_url("rtsp://admin:?*@198.51.100.23:554/live/profile.0")
        assert r["user"] == "admin"
        assert r["passwd"] == "?*"
        assert r["host"] == "198.51.100.23"
        assert r["port"] == 554
        assert r["path"] == "/live/profile.0"

    def test_dahua_path_with_query(self):
        """Dahua paths have ? in them — must not be confused with password ?."""
        r = parse_rtsp_url("rtsp://admin:123@h:554/cam/realmonitor?channel=1&subtype=0")
        assert r["user"] == "admin"
        assert r["passwd"] == "123"
        assert r["path"] == "/cam/realmonitor?channel=1&subtype=0"

    def test_no_userinfo(self):
        r = parse_rtsp_url("rtsp://h:554/")
        assert r["user"] is None
        assert r["passwd"] is None

    def test_empty_password(self):
        r = parse_rtsp_url("rtsp://admin:@h/")
        assert r["user"] == "admin"
        assert r["passwd"] == ""

    def test_no_path(self):
        assert parse_rtsp_url("rtsp://h:554")["path"] == "/"

    def test_rejects_non_rtsp_scheme(self):
        with pytest.raises(ValueError):
            parse_rtsp_url("http://h/")

    def test_roundtrip_special_chars(self):
        for user, passwd in [("admin", "?*"), ("u", "a@b"), ("u", "a/b"),
                             ("u", "pass with spaces"), ("u", "")]:
            url = build_rtsp_url("h", 554, "/x", user, passwd)
            r = parse_rtsp_url(url)
            assert r["user"] == user
            assert r["passwd"] == passwd


class TestBasicAuth:
    def test_rfc_example(self):
        """Aladdin:open sesame → QWxhZGRpbjpvcGVuIHNlc2FtZQ== (RFC 7617)."""
        assert build_basic_auth("Aladdin", "open sesame") == "Basic QWxhZGRpbjpvcGVuIHNlc2FtZQ=="


class TestParseDigestChallenge:
    def test_rtsp_hikvision_style(self):
        r = parse_digest_challenge('Digest realm="IP Camera(ABCDE)", nonce="1234567890abcdef"')
        assert r["realm"] == "IP Camera(ABCDE)"
        assert r["nonce"] == "1234567890abcdef"
        assert r["qop"] is None

    def test_with_qop(self):
        r = parse_digest_challenge('Digest realm="r", nonce="n", qop="auth", opaque="o"')
        assert r["qop"] == "auth"
        assert r["opaque"] == "o"

    def test_stale(self):
        assert parse_digest_challenge('Digest realm="r", nonce="n", stale=true')["stale"] == "true"

    def test_non_digest(self):
        assert all(v is None for v in parse_digest_challenge('Basic realm="something"').values())

    def test_empty(self):
        assert all(v is None for v in parse_digest_challenge("").values())


class TestBuildDigestAuth:
    def test_classic_digest_formula(self):
        user, passwd = "Mufasa", "Circle Of Life"
        realm = "testrealm@host.com"
        nonce = "dcd98b7102dd2f0e8b11d0f600bfb0c093"
        method, uri = "GET", "/dir/index.html"
        ha1 = hashlib.md5(f"{user}:{realm}:{passwd}".encode()).hexdigest()
        ha2 = hashlib.md5(f"{method}:{uri}".encode()).hexdigest()
        expected = hashlib.md5(f"{ha1}:{nonce}:{ha2}".encode()).hexdigest()
        h = build_digest_auth(method=method, uri=uri, realm=realm,
                              nonce=nonce, user=user, passwd=passwd)
        assert f'response="{expected}"' in h
        assert 'username="Mufasa"' in h
        assert 'realm="testrealm@host.com"' in h

    def test_qop_auth_nc_cnonce_formula(self):
        user, passwd = "admin", "pw"
        realm, nonce = "r", "n"
        method, uri = "DESCRIBE", "/live"
        nc, cnonce, qop = "00000001", "cnonce123", "auth"
        ha1 = hashlib.md5(f"{user}:{realm}:{passwd}".encode()).hexdigest()
        ha2 = hashlib.md5(f"{method}:{uri}".encode()).hexdigest()
        expected = hashlib.md5(f"{ha1}:{nonce}:{nc}:{cnonce}:{qop}:{ha2}".encode()).hexdigest()
        h = build_digest_auth(method=method, uri=uri, realm=realm, nonce=nonce,
                              user=user, passwd=passwd, qop=qop, nc=nc, cnonce=cnonce)
        assert f'response="{expected}"' in h
        assert f"nc={nc}" in h
        assert f'cnonce="{cnonce}"' in h

    def test_qop_requires_nc_cnonce(self):
        with pytest.raises(ValueError):
            build_digest_auth("GET", "/", "r", "n", "u", "p", qop="auth")

    def test_rejects_unsupported_algorithm(self):
        with pytest.raises(ValueError):
            build_digest_auth("GET", "/", "r", "n", "u", "p", algorithm="SHA-256")
