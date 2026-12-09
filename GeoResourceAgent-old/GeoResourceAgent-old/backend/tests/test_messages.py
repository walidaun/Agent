import pytest


@pytest.mark.asyncio
async def test_list_messages_empty(auth_client):
    create = await auth_client.post("/api/v1/conversations/", json={"title": "Chat"})
    conv_id = create.json()["id"]
    res = await auth_client.get(f"/api/v1/conversations/{conv_id}/messages/")
    assert res.status_code == 200
    assert res.json() == []


@pytest.mark.asyncio
async def test_list_messages_requires_auth(client):
    res = await client.get("/api/v1/conversations/1/messages/")
    assert res.status_code in (401, 422)
