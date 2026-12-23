"""Let an AI agent use SegCraft. `segcraft mcp` speaks the Model Context Protocol over standard input and output.

Every tool calls the function of the same name in `segcraft.api`. Work that can take minutes becomes a job, so the agent
gets an answer at once and can watch, stop and inspect it. Results go into the job's own folder and nowhere else.
"""

from __future__ import annotations

import functools
import io
import time
from pathlib import Path
from typing import Any, Callable

from segcraft import __version__, api
from segcraft.errors import InputError, MissingPackage, SegCraftError
from segcraft.jobs import ACTIVE, Jobs
from segcraft.models.catalog import list_models

LONGEST_SIDE = 1280  # of a picture an agent gets to see
WAIT = 50  # seconds; clients give up on a call after about a minute
INSTRUCTIONS = """\
SegCraft labels every pixel of images and videos, and trains a model on the user's own labeled images.

predict, train, evaluate, compare and export_model start a job and return its id. Call get_job until its status is
completed, failed or canceled. Then look at the result with show_picture before you describe it. One job runs at a time.

Check labeled data with check_data before training. Tell the user when a model's weights are for research only.
If no trained model knows the class the user needs, draft masks with model "any-class" and the class names, ask the user to
correct them, and train on the corrected masks."""


def create_server(outputs: Path = Path("outputs")) -> Any:
    try:
        from mcp.server.mcpserver import Image, MCPServer
        from mcp.server.mcpserver.exceptions import ToolError
    except ModuleNotFoundError as exc:
        raise MissingPackage("Using SegCraft from an AI agent needs one more package.", hint='Run: pip install "segcraft[mcp]"') from exc

    server = MCPServer("SegCraft", version=__version__, instructions=INSTRUCTIONS, log_level="WARNING")
    jobs = Jobs(outputs / "agent")
    settings = {"runtime": {"output": str(outputs)}}

    def tool(function: Callable[..., Any]) -> Callable[..., Any]:
        """Register a tool whose errors tell the agent what to do next."""

        @functools.wraps(function)
        def explained(*args: Any, **kwargs: Any) -> Any:
            try:
                return function(*args, **kwargs)
            except SegCraftError as error:
                raise ToolError(f"{error} [{error.code}]") from error
            except KeyError as error:
                raise ToolError(f"There is no job or file called {error}. list_jobs shows the jobs. [not_found]") from error

        return server.tool(structured_output=False)(explained)

    def start(title: str, function: Callable[..., dict[str, Any]], *args: Any, target: str = "", **options: Any) -> dict[str, Any]:
        job_id = jobs.open(title)

        def work(output: Path, on_progress: Any, should_stop: Any) -> dict[str, Any]:
            hooks = {"on_progress": on_progress} | ({} if function is api.export else {"should_stop": should_stop})
            return function(*args, output=output / target, config=settings, **options, **hooks)

        jobs.start(job_id, work)
        return {"job_id": job_id, "status": "queued", "next": "Call get_job with this id."}

    @tool
    def models() -> dict[str, Any]:
        """List the trained models by name, with what they know and whether their weights may be used commercially."""
        return {"models": list_models()}

    @tool
    def check_data(images: str, masks: str, classes: list[str] | None = None) -> dict[str, Any]:
        """Find mistakes in labeled images before training: missing masks, wrong sizes, ids without a class.

        Args:
            images: Folder with images.
            masks: Folder with one mask per image, same file name, one class id per pixel.
            classes: Class names starting with id 0.
        """
        return api.check_data(images, masks, classes=classes, config=settings)

    @tool
    def predict(
        source: str,
        model: str | None = None,
        classes: list[str] | None = None,
        max_seconds: float | None = None,
        every: int | None = None,
        save_masks: bool | None = None,
    ) -> dict[str, Any]:
        """Label every pixel of an image, a folder of images, a video or a video link. Starts a job.

        Args:
            source: Path or link.
            model: A name from models, a model file from train, or a Hugging Face id. Leave out for everyday things.
            classes: Only for the model any-class, which looks for what you name. The first one must be "background".
            max_seconds: Stop after this many seconds of video.
            every: Use every Nth video frame.
            save_masks: Write class ids as PNG. On by default for images, off for video.
        """
        options = {"model": model, "classes": classes, "max_seconds": max_seconds, "every": every, "save_masks": save_masks}
        return start(f"predict {source}", api.predict, source, **options)

    @tool
    def train(
        images: str,
        masks: str,
        classes: list[str],
        model: str | None = None,
        epochs: int | None = None,
        batch_size: int | None = None,
        val_images: str | None = None,
        val_masks: str | None = None,
        resume: str | None = None,
    ) -> dict[str, Any]:
        """Train a model on labeled images. Starts a job that can take hours; the result is one model file.

        Args:
            images: Folder with images.
            masks: Folder with one mask per image, same file name, one class id per pixel.
            classes: Class names starting with id 0, usually "background".
            model: What to start from: a name from models, a model file, or a Hugging Face id.
            epochs: Passes over the images (default 30).
            batch_size: Images per step (default 4). Lower it when the GPU runs out of memory.
            val_images: Images to score on. By default a fifth of the images is held out.
            val_masks: Masks for val_images.
            resume: A last.pt file, to continue a training that was stopped.
        """
        options = {"classes": classes, "model": model, "epochs": epochs, "batch_size": batch_size, "resume": resume}
        return start(f"train on {images}", api.train, images, masks, val_images=val_images, val_masks=val_masks, **options)

    @tool
    def evaluate(images: str, masks: str, model: str | None = None, classes: list[str] | None = None) -> dict[str, Any]:
        """Score a model against labeled images: mean IoU, and IoU, precision and recall of every class. Starts a job.

        Args:
            images: Folder with images the model was not trained on.
            masks: Folder with their masks.
            model: A name from models, or a model file.
            classes: Names of the ids in the masks, when they are not the classes of the model.
        """
        return start(f"evaluate on {images}", api.evaluate, images, masks, model=model, classes=classes)

    @tool
    def compare(models: list[str], images: str, masks: str, classes: list[str] | None = None) -> dict[str, Any]:
        """Score several models on the same labeled images, with speed, size and license, and show examples. Starts a job.

        Args:
            models: Names from models, or model files.
            images: Folder with images the models were not trained on.
            masks: Folder with their masks.
            classes: Names of the ids in the masks. Without it, the first model says what they mean.
        """
        return start(f"compare {len(models)} models", api.compare, models, images, masks, classes=classes)

    @tool
    def export_model(model: str) -> dict[str, Any]:
        """Write a model as an ONNX file for programs without PyTorch, and check it. Starts a job.

        Args:
            model: A model file from train, or a name from models.
        """
        return start(f"export {model}", api.export, model, target="model.onnx")

    @tool
    def list_jobs() -> dict[str, Any]:
        """List the jobs, newest first."""
        return {"jobs": jobs.recent()}

    @tool
    def get_job(job_id: str, wait_seconds: int = 20) -> dict[str, Any]:
        """Show the status, the progress and, once completed, the summary and files of a job.

        Args:
            job_id: The id that the starting tool returned.
            wait_seconds: How long to wait for the job to end before answering (0 to 50).
        """
        until = time.monotonic() + min(max(wait_seconds, 0), WAIT)
        while (job := jobs.get(job_id))["status"] in ACTIVE and time.monotonic() < until:
            time.sleep(0.2)
        return {**job, "folder": str((jobs.folder(job_id) / "output").resolve())}

    @tool
    def stop_job(job_id: str) -> dict[str, str]:
        """Ask a job to stop. Training keeps the last finished epoch.

        Args:
            job_id: The id that the starting tool returned.
        """
        return {"job_id": job_id, "status": jobs.stop(job_id)}

    @tool
    def show_picture(job_id: str, file: str) -> Any:
        """Look at a picture from a completed job, such as overlays/photo.jpg or sheet.jpg.

        Args:
            job_id: The id of the job.
            file: One of the files that get_job lists.
        """
        from PIL import Image as Pictures, UnidentifiedImageError

        try:
            with Pictures.open(jobs.file(job_id, file)) as picture:
                picture = picture.convert("RGB")
        except UnidentifiedImageError as exc:
            raise InputError(f"{file} is not a picture.", hint="Choose a .jpg or .png file of this job.") from exc
        picture.thumbnail((LONGEST_SIDE, LONGEST_SIDE))
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=88)
        return Image(data=buffer.getvalue(), format="jpeg")

    return server


def serve() -> int:
    create_server().run("stdio")
    return 0
