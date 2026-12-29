"""Fetch KITTI 00 from the official synchronized raw drive using ZIP64 byte ranges."""
import io
import subprocess
import zlib
import struct
import zipfile
from concurrent.futures import ThreadPoolExecutor
from PIL import Image
from .exp20_fetch import ROOT,OUT,select,digest

DRIVE="2011_10_03_drive_0027"
URL=f"https://s3.eu-central-1.amazonaws.com/avg-kitti/raw_data/{DRIVE}/{DRIVE}_sync.zip"
SIZE=18349607637
START=SIZE-4194304
CACHE=ROOT/"official"


def get(start,end):
    data = subprocess.check_output(["curl.exe","-fsSL","--max-time","100","--range",f"{start}-{end}",
                                   "--max-filesize",str(end-start+1),URL],stderr=subprocess.DEVNULL)
    assert len(data)==end-start+1
    return data


class Tail(io.BytesIO):
    def tell(self):
        return super().tell()+START

    def seek(self,offset,whence=0):
        return super().seek(offset-START if not whence else offset,whence)+START


def index():
    tail=ROOT/"tail.bin"
    if not tail.exists():
        tail.write_bytes(get(START,SIZE-1))
    with zipfile.ZipFile(Tail(tail.read_bytes())) as z:
        return {int(a.filename[-14:-4]):a for a in z.infolist() if "/image_00/data/" in a.filename and a.filename.endswith(".png")}


def main():
    CACHE.mkdir(parents=True,exist_ok=True)
    info=index()
    df=select()
    def one(i):
        item=info[i]
        path=CACHE/f"{i:06d}.png"
        if path.exists() and zlib.crc32(path.read_bytes())==item.CRC:
            return digest(path)
        old=ROOT/path.name
        if old.exists() and zlib.crc32(old.read_bytes())==item.CRC and old.stat().st_size==item.file_size:
            path.write_bytes(old.read_bytes())
            return digest(path)
        for _ in range(5):
            try:
                start=item.header_offset
                content=get(start,start+item.compress_size+256)
                assert content[:4]==b"PK\x03\x04"
                n,m=struct.unpack_from("<HH",content,26)
                assert content[30:30+n].decode()==item.filename
                data=content[30+n+m:30+n+m+item.compress_size]
                if item.compress_type==8:
                    data=zlib.decompress(data,-15)
                assert zlib.crc32(data)==item.CRC and len(data)==item.file_size
                with Image.open(io.BytesIO(data)) as im:
                    assert im.size==(1241,376)
                    im.load()
                path.write_bytes(data)
                return digest(path)
            except (subprocess.SubprocessError,AssertionError,zlib.error):
                pass
        return ""
    with ThreadPoolExecutor(12) as pool:
        hashes=[]
        for j,h in enumerate(pool.map(one,df.frame)):
            hashes.append(h)
            if j%50==0:
                print(j,hashes.count(""),flush=True)
    assert all(hashes) and len(set(hashes))==len(df)
    df["sha256"]=hashes
    df["crc32"]=[info[i].CRC for i in df.frame]
    df.to_csv(OUT/"manifest.csv",index=False)


if __name__=="__main__":
    main()
