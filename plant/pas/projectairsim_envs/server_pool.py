"""Claim one pre-started ProjectAirSim server per env process.

The hub builds every pas env in its own spawned process and passes no rank to the env constructor,
so the env claims a server itself: the launcher exports PAS_PORTS (comma-separated SERVICES ports of
the servers it started for this run; each server's topics port is services - 1) and PAS_LOCK_DIR, and
each env takes the first port whose lock file it can lock exclusively. The lock is held for the life
of the process, so two envs can never drive one server, and a crashed process releases its server.
"""
import fcntl
import os


class NoFreeServer(RuntimeError):
    pass


def claim_port():
    """Return (services_port, topics_port, lock_fd). Keep lock_fd open for the env's lifetime."""
    ports = [int(p) for p in os.environ["PAS_PORTS"].split(",") if p.strip()]
    lock_dir = os.environ["PAS_LOCK_DIR"]
    os.makedirs(lock_dir, exist_ok=True)
    for port in ports:
        fd = os.open(os.path.join(lock_dir, f"{port}.lock"), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            continue
        os.ftruncate(fd, 0)
        os.write(fd, f"{os.getpid()}\n".encode())
        return port, port - 1, fd
    raise NoFreeServer(f"all {len(ports)} servers in PAS_PORTS are claimed ({lock_dir})")
