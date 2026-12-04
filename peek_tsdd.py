import zipfile, os

folder = r"D:\TRAFFIC SIGN"
found = [os.path.join(folder, f) for f in os.listdir(folder)
         if f.lower().endswith(".zip") and "tsigndet" in f.lower()]
print("Matching zips found:", len(found))

for z in sorted(found):
    print("\n==", os.path.basename(z), "-", round(os.path.getsize(z) / 1e6), "MB")
    try:
        zf = zipfile.ZipFile(z)
        names = zf.namelist()
        print(len(names), "files; first few:", names[:5])
        txt = [n for n in names if n.lower().endswith((".txt", ".xml", ".csv", ".json"))]
        print("annotation-like files:", txt[:5])
        if "annotation" in z.lower() and txt:
            print(zf.read(txt[0]).decode("utf-8", "ignore")[:800])
    except Exception as e:
        print("FAILED:", e)