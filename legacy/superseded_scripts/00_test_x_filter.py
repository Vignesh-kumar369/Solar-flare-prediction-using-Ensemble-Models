from sunpy.net import Fido, attrs as a

r = Fido.search(
    a.Time("2015-03-10T00:00:00", "2015-03-13T00:00:00"),
    a.hek.EventType("FL"),
    a.hek.FL.GOESCls >= "M1.0",
)
t = r[0][["event_starttime", "fl_goescls", "ar_noaanum", "frm_name"]]
df = t.to_pandas()
print("Rows:", len(df))
print(df.to_string())
