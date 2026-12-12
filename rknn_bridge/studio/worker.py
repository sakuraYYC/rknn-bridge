"""A single local job. Only the workspace controller may launch a worker."""

import os
import subprocess
import sys
import traceback
from pathlib import Path

from .files import atomic, child, local, now


def main(argv):
    from .pipeline import execute

    projects, pid, jid = argv
    project = child(Path(projects), pid)
    task = child(local(project, "jobs"), jid)

    def progress(phase, message):
        if (task / "cancel").exists():
            raise InterruptedError
        atomic(task / "progress.json", {"phase": phase, "note": message, "updated": now()})

    # The parent owns the pipe. A stopped service must not start another SDK trial.
    if os.environ.get("RKNN_STUDIO_SUPERVISED") == jid:
        import threading

        def parent_watch():
            try:
                os.read(sys.stdin.fileno(), 1)
            except OSError:
                pass
            os._exit(2)

        threading.Thread(target=parent_watch, daemon=True).start()
    try:
        result = execute(project, task, progress)
        atomic(task / "result.json", result)
        return 0
    except InterruptedError:
        return 2
    except subprocess.CalledProcessError as exc:
        message = f"SDK 进程退出，返回码 {exc.returncode}。请检查编译日志。"
    except (ValueError, RuntimeError) as exc:
        message = str(exc)
    except (OSError, MemoryError) as exc:
        message = "任务无法读写文件或分配内存。请检查磁盘空间、目录权限和容器资源。"
        print(type(exc).__name__, getattr(exc, "errno", None), file=sys.stderr)
    except Exception:
        traceback.print_exc()
        message = "任务执行中断。请检查模型和样本格式，必要时复制日志末尾的错误信息。"
    message = message.replace(str(project), "[项目]").replace(str(Path.home()), "[本机]")
    atomic(task / "error.json", {"error": message[:1200]})
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
