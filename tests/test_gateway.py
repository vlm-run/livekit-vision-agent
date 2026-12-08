from gateway import RealtimeDeltaV1AlphaMessage, observation, sample_interval


def test_sample_interval_uses_the_slower_cap():
    assert sample_interval(8, 20) == 1 / 8
    assert sample_interval(30, 4) == 1 / 4
    assert sample_interval(0, 0) == 0.5


def test_an_item_reads_only_its_own_fields():
    event = {"type": "realtime.delta.v1alpha", "session_id": "s1", "item_id": 4, "frame_id": 3, "content": {"object": "x"}}
    assert RealtimeDeltaV1AlphaMessage.parse(event) == RealtimeDeltaV1AlphaMessage(item_id=4, frame_id=3, content={"object": "x"})


def test_observation_takes_the_items_container_and_drops_a_mask():
    item = RealtimeDeltaV1AlphaMessage(
        item_id=4,
        frame_id=3,
        latency_ms=12.5,
        content={"object": "img.segment.masks", "items": [{"label": "person"}], "mask": {"data": "x" * 500}},
    )
    parsed = observation(item, model="facebook/sam3.1", latency_ms=40)
    assert parsed["items"] == [{"label": "person"}]
    assert parsed["mask"]["data"].startswith("<")
    assert parsed["_vlmrun"]["latency_ms"] == 40
    assert parsed["_vlmrun"]["gateway_ms"] == 12.5
    assert parsed["_vlmrun"]["frame"] == 4


def test_a_chat_models_text_and_json_replies():
    def reply(content):
        return RealtimeDeltaV1AlphaMessage(item_id=1, frame_id=0, content=content).reply

    assert reply({"object": "img.transcribe.text", "text": "A bakery."}) == {"text": "A bakery."}
    assert reply({"object": "img.transcribe.json", "data": {"people": 2}}) == {"people": 2}
    assert reply({"object": "img.transcribe.json", "data": [1, 2]}) == {"value": [1, 2]}


def test_a_chat_models_long_answer_is_published_whole():
    answer = "A forklift carries a pallet between rows of wrapped stock " * 4
    item = RealtimeDeltaV1AlphaMessage(item_id=1, frame_id=0, content={"object": "img.transcribe.text", "text": answer})
    assert observation(item, model="google/gemma4-e2b-it", latency_ms=1)["text"] == answer


def test_speech_has_no_frame():
    event = {"type": "realtime.delta.v1alpha", "item_id": 7, "content": {"object": "aud.transcribe.segments", "items": []}}
    item = RealtimeDeltaV1AlphaMessage.parse(event)
    assert item.frame_id is None
    assert observation(item, model="vlm-run/live-preview", latency_ms=0)["_vlmrun"]["frame"] is None
