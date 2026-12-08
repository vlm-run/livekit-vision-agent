from gateway import item_content, observation, sample_interval


def test_sample_interval_uses_the_slower_cap():
    assert sample_interval(8, 20) == 1 / 8
    assert sample_interval(30, 4) == 1 / 4
    assert sample_interval(0, 0) == 0.5


def test_observation_takes_the_items_container_and_drops_a_mask():
    event = {
        "type": "realtime.delta.v1alpha",
        "frame_id": 3,
        "latency_ms": 12.5,
        "content": {"object": "img.segment.masks", "items": [{"label": "person"}], "mask": {"data": "x" * 500}},
    }
    parsed = observation(event, model="facebook/sam3.1", latency_ms=40)
    assert parsed["items"] == [{"label": "person"}]
    assert parsed["mask"]["data"].startswith("<")
    assert parsed["_vlmrun"]["latency_ms"] == 40
    assert parsed["_vlmrun"]["gateway_ms"] == 12.5
    assert parsed["_vlmrun"]["frame"] == 4


def test_a_chat_models_text_and_json_replies():
    assert item_content({"object": "img.transcribe.text", "text": "A bakery."}) == {"text": "A bakery."}
    assert item_content({"object": "img.transcribe.json", "data": {"people": 2}}) == {"people": 2}
    assert item_content({"object": "img.transcribe.json", "data": [1, 2]}) == {"value": [1, 2]}
