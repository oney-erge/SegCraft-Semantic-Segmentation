import json
import sys

import anyio
import pytest
from conftest import draw_scene
from PIL import Image

pytest.importorskip("mcp")
from mcp import Client  # noqa: E402
from mcp.client.stdio import StdioServerParameters, stdio_client  # noqa: E402

from segcraft.mcp_server import create_server  # noqa: E402


def talk(server, conversation):
    """Run an async conversation with a server and return what it returns."""

    async def run():
        async with Client(server) as client:
            return await conversation(client)

    return anyio.run(run)


async def call(client, name, **arguments):
    result = await client.call_tool(name, arguments)
    texts = [part.text for part in result.content if part.type == "text"]
    return result, json.loads(texts[0]) if texts and not result.is_error else texts


async def finish(client, started):
    job = started
    while job["status"] in {"queued", "running", "canceling"}:
        _, job = await call(client, "get_job", job_id=started["job_id"], wait_seconds=20)
    return job


def test_an_agent_can_train_a_model_use_it_and_look_at_the_result(tiny_model, scenes, tmp_path):
    images, masks = scenes(6)
    start = tiny_model().save(tmp_path / "start.pt")

    async def conversation(client):
        names = ["background", "square", "disk"]
        data = {"images": str(images), "masks": str(masks), "classes": names}
        _, checked = await call(client, "check_data", **data)
        assert checked["pairs"] == 6
        _, started = await call(client, "train", **data, model=str(start), epochs=1, batch_size=2)
        trained = await finish(client, started)
        assert trained["status"] == "completed", trained
        model = trained["summary"]["files"]["model"]
        _, started = await call(client, "predict", source=str(images / "scene_00.png"), model=model)
        predicted = await finish(client, started)
        assert predicted["status"] == "completed", predicted
        shown, _ = await call(client, "show_picture", job_id=started["job_id"], file="overlays/scene_00.jpg")
        return shown.content[0]

    picture = talk(create_server(tmp_path / "out"), conversation)
    assert picture.type == "image" and picture.mime_type == "image/jpeg"


def test_errors_say_what_to_do_next(tmp_path):
    async def conversation(client):
        failed, text = await call(client, "check_data", images=str(tmp_path / "none"), masks=str(tmp_path))
        assert failed.is_error and "Folder not found" in text[0] and "[invalid_input]" in text[0]
        failed, text = await call(client, "get_job", job_id="000000000000")
        assert failed.is_error and "[not_found]" in text[0]
        _, started = await call(client, "predict", source=str(tmp_path / "missing.jpg"))
        return await finish(client, started)

    job = talk(create_server(tmp_path / "out"), conversation)
    assert job["status"] == "failed" and job["error"]["code"] == "invalid_input"


def test_files_outside_a_job_cannot_be_read(tmp_path):
    Image.fromarray(draw_scene(1)[0]).save(tmp_path / "private.png")

    async def conversation(client):
        _, started = await call(client, "predict", source=str(tmp_path / "missing.jpg"))
        await finish(client, started)
        failed, text = await call(client, "show_picture", job_id=started["job_id"], file="../../../../private.png")
        return failed.is_error, text

    failed, text = talk(create_server(tmp_path / "out"), conversation)
    assert failed and "[not_found]" in text[0]


def test_the_command_speaks_only_the_protocol(tmp_path):
    """A stray print on standard output would break every client."""
    command = StdioServerParameters(command=sys.executable, args=["-m", "segcraft.cli.main", "mcp"], cwd=str(tmp_path))

    async def conversation(client):
        tools = {tool.name for tool in (await client.list_tools()).tools}
        _, listed = await call(client, "models")
        return tools, listed["models"]

    tools, models = talk(stdio_client(command), conversation)
    assert {"predict", "train", "evaluate", "compare", "get_job", "stop_job", "show_picture"} <= tools
    assert models[0]["name"] == "everyday"
