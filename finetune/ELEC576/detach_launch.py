"""
detach_launch.py - start a command on this Windows machine so that it keeps running after
the SSH session that launched it ends (no admin rights needed, if the SSH server allows it).

Windows' OpenSSH server puts everything you start into a "job" that is killed on disconnect.
This launcher asks Windows to start the command outside that job (CREATE_BREAKAWAY_FROM_JOB),
detached from the console, with all output going to a log file.

Usage (from the finetune folder):
    python ELEC576\\detach_launch.py --log ELEC576\\logs\\NAME.log -- python -u ELEC576\\some_script.py --args

    "python" as the first word of the command is replaced by the current interpreter
    (your activated conda env), so the detached run uses the same environment.

Afterwards:
    Get-Content ELEC576\\logs\\NAME.log -Wait -Tail 20     # follow the log
    Get-Process -Id <pid>                                  # still running?
    Stop-Process -Id <pid>                                 # stop it
"""
import argparse
import datetime
import os
import subprocess
import sys

DETACHED_PROCESS = 0x00000008
CREATE_NEW_PROCESS_GROUP = 0x00000200
CREATE_BREAKAWAY_FROM_JOB = 0x01000000


def main():
    if "--" not in sys.argv:
        sys.exit("Usage: python detach_launch.py --log LOGFILE -- COMMAND [ARGS...]")
    split = sys.argv.index("--")
    p = argparse.ArgumentParser()
    p.add_argument("--log", required=True, help="File that receives the command's stdout and stderr.")
    args = p.parse_args(sys.argv[1:split])
    cmd = sys.argv[split + 1:]
    if not cmd:
        sys.exit("No command given after --")
    if cmd[0].lower() in ("python", "python.exe", "python3"):
        cmd[0] = sys.executable

    log_path = os.path.abspath(args.log)
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    log = open(log_path, "ab")
    log.write(("\n===== %s  launched: %s\n" % (datetime.datetime.now(), subprocess.list2cmdline(cmd)))
              .encode())
    log.flush()

    try:
        proc = subprocess.Popen(
            cmd, cwd=os.getcwd(), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
            creationflags=DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP | CREATE_BREAKAWAY_FROM_JOB,
            close_fds=True)
    except OSError as e:
        sys.exit("Could not start the command outside the SSH job (%s).\n"
                 "This SSH server does not allow breakaway, so detached runs will not survive a "
                 "disconnect on this machine." % e)

    pid_file = log_path + ".pid"
    with open(pid_file, "w") as f:
        f.write(str(proc.pid))
    print("Started PID %d (outside the SSH job)" % proc.pid)
    print("Log: %s" % log_path)
    print("Follow: Get-Content \"%s\" -Wait -Tail 20" % log_path)
    print("Stop:   Stop-Process -Id %d" % proc.pid)


if __name__ == "__main__":
    main()
