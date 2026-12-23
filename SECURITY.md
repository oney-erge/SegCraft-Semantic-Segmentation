# Security Policy

## Scope

SegCraft is a local toolkit for one person on their own machine. The browser app (`segcraft web`)
listens on `127.0.0.1` by default (`SEGCRAFT_HOST` or `--host` changes that) and has no
authentication, user accounts, TLS, or rate limiting. Do not expose it to a network or the
internet, and do not put it behind a public proxy or tunnel. It refuses requests that other
websites send through your browser.

The provided Docker Compose file publishes the port on `127.0.0.1` only. Inside the container the
server binds to `0.0.0.0`, so changing that host mapping changes the security boundary.

## What it processes

- **Images, videos and links.** Files are decoded on your machine by Pillow, OpenCV and FFmpeg. A
  link is downloaded with `yt-dlp`. Treat files from untrusted sources like any other untrusted
  media, and keep these packages up to date.
- **Model weights.** Trained models are downloaded from their publishers (Hugging Face, PyTorch) the
  first time they are used. SegCraft's own code makes no other network requests and does not upload
  your images, videos or results.
- **Model files.** Files written by `segcraft train` are opened with PyTorch's `weights_only` mode,
  which does not run code from the file.
- **AI assistants.** `segcraft mcp` lets the program that started it read any image, video or folder you can read, and
  start jobs on your GPU. It writes only into its own job folders. Pictures the assistant looks at are sent to whatever
  service runs that assistant.
- **Settings.** A YAML file can name any path the process can read or write. Only use files you trust.

Results are written to the output folder. They contain your images, so handle them like the input.

## Known limits

| Limit | Why it matters |
|---|---|
| No authentication in the browser app | Anyone who can reach the port can upload media, start jobs, and download results. |
| Plain HTTP | Nothing on the connection is protected if it crosses a network. |
| No quotas | A caller can fill the disk or keep the GPU busy with large jobs. |

## Reporting a vulnerability

Use the **Report a vulnerability** button on the repository's Security tab if it is shown, instead
of opening a public issue.

If that button is not available, open a minimal issue asking for a private contact method. Do not
put exploit details, private media, or local paths in the public issue.

## Disclaimer

SegCraft is provided without warranty under the [MIT License](LICENSE.md). It reads and writes
files and uses your GPU. Review the settings you run and keep copies of anything important.
