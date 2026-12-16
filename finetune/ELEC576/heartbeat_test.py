"""ELEC576: background-run test. Writes the current time to logs/heartbeat.txt every 10 s for 15 min.
If the timestamp keeps updating after you disconnect SSH, the launcher survives disconnects."""
import datetime, os, time
here = os.path.dirname(os.path.abspath(__file__))
os.makedirs(os.path.join(here, "logs"), exist_ok=True)
for i in range(90):
    with open(os.path.join(here, "logs", "heartbeat.txt"), "w") as f:
        f.write("%s  (beat %d of 90, pid %d)\n" % (datetime.datetime.now(), i + 1, os.getpid()))
    time.sleep(10)
