"""Teaching aiortc to negotiate H.265, and refusing to negotiate VP8.

Two halves of one decision (`docs/transports.md` §15a/§15b):

* aiortc ships VP8 and H.264 only. depackr depacketizes H.265 already, and the
  WHEP machinery is identical for both, so H.265 is added to aiortc's codec
  registry. That buys exactly one thing — H.265 in the SDP offer, so the server
  agrees to send it. Reception needs no help: the tap is below routing, so
  every decrypted packet reaches us whatever the payload type.
* aiortc would otherwise offer VP8, which depackr **cannot** depacketize. A VP8
  answer would produce a stream we receive perfectly and cannot read: a
  capture-time failure after every protocol step succeeded. Constraining the
  offer makes that unrepresentable rather than merely detectable.

`CODECS` is a module-global in aiortc, so every test here restores it.
"""
from __future__ import annotations

import pytest

pytest.importorskip("aiortc")

from aiortc.codecs import CODECS
from aiortc.rtcrtpparameters import RTCRtpCodecParameters

from depackr.transports._whep_codecs import (
    _NEEDS_REGISTRATION,
    H265_MIME,
    VP9_MIME,
    WHEP_CODECS,
    codec_preferences,
    register_h265,
    register_offer_codecs,
    register_vp9,
)


@pytest.fixture(autouse=True)
def restore_registry():
    """aiortc's CODECS is process-global; leaking into other tests is worse
    than the thing being tested."""
    saved = {kind: list(entries) for kind, entries in CODECS.items()}
    yield
    for kind, entries in saved.items():
        CODECS[kind][:] = entries


def _video():
    return [(c.mimeType, c.payloadType) for c in CODECS["video"]]


def _all_payload_types():
    return [c.payloadType for entries in CODECS.values() for c in entries]


def test_h265_is_absent_until_registered():
    """Non-vacuity: if aiortc ever ships H.265, this whole module is moot and
    should be deleted rather than left registering a duplicate."""
    assert not any(mime == H265_MIME for mime, _ in _video())


def test_vp9_is_absent_until_registered():
    """The fact that separates VP9 from VP8. VP8 needed only a line in
    `WHEP_CODECS`; VP9 needs the H.265-style registry append, because aiortc
    ships neither a VP9 encoder nor a table entry for it."""
    assert not any(mime == VP9_MIME for mime, _ in _video())


def test_the_registration_set_matches_what_aiortc_actually_lacks():
    """`_NEEDS_REGISTRATION` is a claim about a third party, so it is checked
    against the live table rather than maintained by memory.

    Both directions matter. A codec listed here that aiortc *does* ship would
    make `register_offer_codecs` burn two payload types on a duplicate; one
    missing would be offered only by accident of another codec's registration,
    or not at all.
    """
    shipped = {mime for mime, _ in _video()}
    should_register = {mime for mime in WHEP_CODECS if mime not in shipped}

    assert _NEEDS_REGISTRATION == should_register, (
        f"aiortc ships {sorted(shipped)}; WHEP_CODECS wants "
        f"{sorted(WHEP_CODECS)}, so the set needing registration is "
        f"{sorted(should_register)}"
    )


@pytest.mark.parametrize("register,mime", [
    (register_h265, H265_MIME),
    (register_vp9, VP9_MIME),
])
def test_registering_adds_the_codec_and_its_rtx_partner(register, mime):
    """Every entry aiortc creates is a pair. A lone codec is a table shape it
    has never held, and the likeliest source of an interop surprise.

    No payload number is asserted — that is
    `test_the_payload_type_is_derived_not_hardcoded`'s job, and pinning one
    here would break the moment a second codec registers ahead of it, which
    is exactly what adding VP9 did to H.265's old 103.
    """
    register()

    video = _video()
    assert any(m == mime for m, _ in video), video

    pt = next(p for m, p in video if m == mime)
    rtx = [c for c in CODECS["video"]
           if c.mimeType == "video/rtx" and c.parameters.get("apt") == pt]
    assert len(rtx) == 1, f"no video/rtx partner pointing at {mime}"
    assert rtx[0].payloadType == pt + 1


def test_registering_twice_is_idempotent_across_both_codecs():
    """`register_offer_codecs` runs on every session in a long-lived process,
    and the registry is process-global — a second call that appended again
    would burn two payload types per session until the range ran out."""
    register_offer_codecs()
    first = _video()

    register_offer_codecs()

    assert _video() == first


def test_two_registered_codecs_do_not_collide():
    """Each registration consumes a codec/rtx pair, so the second has to start
    above the first's partner rather than at the same derived slot."""
    register_offer_codecs()

    types = [pt for _, pt in _video()]
    assert len(types) == len(set(types)), f"duplicate payload types: {types}"


def test_the_payload_type_is_derived_not_hardcoded():
    """An aiortc release that adds one codec must not collide with us.

    103 happens to be free today. Pin the *rule*, not the number: squat the
    next few slots and the registration has to move above them.
    """
    CODECS["video"].append(RTCRtpCodecParameters(
        mimeType="video/AV1", clockRate=90000, payloadType=110))

    register_h265()

    h265_pt = next(pt for mime, pt in _video() if mime == H265_MIME)
    assert h265_pt == 111, f"derived {h265_pt}, expected max(existing)+1"


def test_derivation_considers_audio_too():
    """Payload types are shared across the bundle, and audio/opus already sits
    at 96 in the dynamic range — scanning only video would be luck."""
    CODECS["audio"].append(RTCRtpCodecParameters(
        mimeType="audio/nonsense", clockRate=48000, payloadType=120))

    register_h265()

    h265_pt = next(pt for mime, pt in _video() if mime == H265_MIME)
    assert h265_pt == 121


def test_registering_twice_is_a_no_op():
    """A second capture in the same process must not stack duplicate entries
    and burn two more payload types."""
    register_h265()
    after_first = _video()
    register_h265()

    assert _video() == after_first


def test_no_duplicate_payload_types_result():
    register_h265()
    types = _all_payload_types()
    assert len(types) == len(set(types)), sorted(types)


def test_it_refuses_rather_than_overflow_the_dynamic_range():
    """96-127 is all there is. Silently emitting 128 would be an offer no
    server can parse, which is worse than declining."""
    CODECS["video"].append(RTCRtpCodecParameters(
        mimeType="video/filler", clockRate=90000, payloadType=127))

    with pytest.raises(RuntimeError, match="payload type"):
        register_h265()


# ── Constraining the offer ───────────────────────────────────────────────────

def test_preferences_are_exactly_what_depackr_can_read():
    register_offer_codecs()
    mimes = [c.mimeType for c in codec_preferences()]

    assert set(mimes) == set(WHEP_CODECS)


def test_the_collective_registrar_covers_every_offered_codec():
    """`register_offer_codecs` is driven by `WHEP_CODECS` itself, so adding a
    codec to the offer list cannot leave it unregistered — the failure mode
    that would otherwise show up as a server-side 400 with no local symptom.
    """
    register_offer_codecs()

    offered = {c.mimeType for c in codec_preferences()}
    assert offered == set(WHEP_CODECS), sorted(offered)


def test_vp8_is_offered_without_a_registry_patch():
    """VP8 is the one video codec in scope aiortc already ships.

    H.265 needs :func:`register_h265` before it can be offered; VP8 needs
    nothing, so this asserts against a *pristine* registry — calling
    ``register_h265`` here would hide a regression where VP8 only appears as a
    side effect of that patch.
    """
    mimes = [c.mimeType for c in codec_preferences()]

    assert "video/VP8" in mimes


def test_both_h264_profiles_survive_into_the_preferences():
    """aiortc advertises H.264 twice, at two `profile-level-id` values.

    Keeping one per mime type looks tidy and silently narrows interop: a
    server that speaks only the dropped profile fails to negotiate for no
    reason. Caught by reading a generated offer, not by a green test — the
    SDP assertion below is satisfied by either profile.
    """
    register_h265()
    profiles = [c.parameters.get("profile-level-id")
                for c in codec_preferences() if c.mimeType == "video/H264"]

    assert sorted(profiles) == ["42001f", "42e01f"], profiles


def test_preferences_keep_h264_ahead_of_h265():
    """Order is preference. H.264 is the codec with an upstream precedent;
    H.265 is the one depackr is first to attempt (§15a)."""
    register_h265()
    mimes = [c.mimeType for c in codec_preferences()]

    assert mimes.index("video/H264") < mimes.index(H265_MIME)


def test_retransmission_is_not_advertised():
    """The registry keeps the codec/rtx pairing; the offer does not carry it.

    depackr forfeits NACK by overriding the tap (§11b), so advertising
    retransmission would invite a server to rely on something we never do.
    """
    register_h265()
    assert "video/rtx" not in [c.mimeType for c in codec_preferences()]


def test_preferences_include_h265_only_after_registration():
    before = [c.mimeType for c in codec_preferences()]
    assert H265_MIME not in before

    register_h265()
    assert H265_MIME in [c.mimeType for c in codec_preferences()]


def test_the_generated_offer_advertises_every_video_codec_in_scope():
    """The end-to-end proof, on a real SDP offer rather than a capability list.

    Everything above is bookkeeping if the negotiation does not carry it.
    """
    import asyncio

    from aiortc import RTCConfiguration, RTCPeerConnection

    register_h265()

    async def build_offer():
        pc = RTCPeerConnection(RTCConfiguration(iceServers=[]))
        try:
            transceiver = pc.addTransceiver("video", direction="recvonly")
            transceiver.setCodecPreferences(codec_preferences())
            offer = await pc.createOffer()
            return offer.sdp
        finally:
            await pc.close()

    sdp = asyncio.run(build_offer())

    assert "H265" in sdp, sdp
    assert "H264" in sdp, sdp
    assert "VP8" in sdp, sdp
    # The negative, so this cannot pass by simply offering everything. With
    # VP8 in scope, `video/rtx` is the only video capability aiortc advertises
    # that we still exclude — it is the end-to-end form of
    # `test_retransmission_is_not_advertised`, which checks the same property
    # one layer up on the capability list.
    assert "rtx" not in sdp, "an out-of-scope codec survived into the offer"
