import time
from sunpy.net import Fido, attrs as a
from astropy.utils.data import conf as astropy_conf
astropy_conf.remote_timeout = 30.0

for label, q in [
    ("1-day SWPC", (a.Time("2015-01-01T00:00:00", "2015-01-02T00:00:00"), a.hek.EventType("FL"), a.hek.FRM.Name == "SWPC")),
    ("7-day SWPC", (a.Time("2015-01-01T00:00:00", "2015-01-08T00:00:00"), a.hek.EventType("FL"), a.hek.FRM.Name == "SWPC")),
    ("7-day SSW",  (a.Time("2015-01-01T00:00:00", "2015-01-08T00:00:00"), a.hek.EventType("FL"), a.hek.FRM.Name == "SSW Latest Events")),
]:
    t0 = time.time()
    res = Fido.search(*q)
    dt = time.time() - t0
    rows = len(res[0]) if len(res) > 0 else 0
    print(f"{label}: {dt:.2f}s, rows={rows}", flush=True)
