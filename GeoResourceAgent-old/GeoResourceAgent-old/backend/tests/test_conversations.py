import pytest


@pytest.mark.asyncio
async def test_create_conversation(auth_client):
    res = await auth_client.post("/api/v1/conversations/", json={"title": "My Chat"})
    assert res.status_code == 200
    assert res.json()["title"] == "My Chat"


@pytest.mark.asyncio
async def test_create_conversation_auto_title(auth_client):
    res = await auth_client.post("/api/v1/conversations/", json={"title": ""})
    assert res.status_code == 200
    assert res.json()["title"] != ""


@pytest.mark.asyncio
async def test_list_conversations(auth_client):
    await auth_client.post("/api/v1/conversations/", json={"title": "Chat A"})
    await auth_client.post("/api/v1/conversations/", json={"title": "Chat B"})
    res = await auth_client.get("/api/v1/conversations/")
    assert res.status_code == 200
    assert len(res.json()) == 2


@pytest.mark.asyncio
async def test_rename_conversation(auth_client):
    create = await auth_client.post("/api/v1/conversations/", json={"title": "Old Title"})
    conv_id = create.json()["id"]
    res = await auth_client.patch(f"/api/v1/conversations/{conv_id}", json={"title": "New Title"})
    assert res.status_code == 200
    assert res.json()["title"] == "New Title"


@pytest.mark.asyncio
async def test_delete_conversation(auth_client):
    create = await auth_client.post("/api/v1/conversations/", json={"title": "To Delete"})
    conv_id = create.json()["id"]
    res = await auth_client.delete(f"/api/v1/conversations/{conv_id}")
    assert res.status_code == 200
    assert "deleted" in res.json()["detail"].lower()


@pytest.mark.asyncio
async def test_delete_other_users_conversation(auth_client, client):
    await client.post("/api/v1/users/register", json={"email": "other@test.com", "password": "pass123"})
    login = await client.post("/api/v1/users/login", json={"email": "other@test.com", "password": "pass123"})
    other_token = login.json()["access_token"]
    other_headers = {"Authorization": f"Bearer {other_token}"}
    create = await auth_client.post("/api/v1/conversations/", json={"title": "Mine"})
    conv_id = create.json()["id"]
    res = await client.delete(f"/api/v1/conversations/{conv_id}", headers=other_headers)
    assert res.status_code == 404
