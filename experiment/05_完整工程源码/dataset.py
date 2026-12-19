"""Fixed sample IDs; test retrieval is explicit. No fitting on validation images."""
from pathlib import Path
import csv,hashlib,io,urllib.request,zipfile,struct,gzip
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
DATA=HERE/'data'
HASH='e1b683cc211604fe8fd8c4417e6a69f31380e0c61d4af22e93cc21e9257ffedd'
SPLIT='f659163bf5a59edf720c357b5e7a3be45de924b2de296a2f217926a6c24cb698'
import tempfile,json
def cache(path,buf):
    path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:f.write(buf)
    Path(f.name).replace(path)
def download(url):
    with urllib.request.urlopen(url,timeout=90) as response:
        return response.read()
def check(content,sha):
    if hashlib.sha256(content).hexdigest()!=sha:raise ValueError('Unexpected SHA256')
    return content
def uci(part):
    if part not in ('train','val','test'):raise KeyError(part)
    path=DATA/'optdigits.tra'
    if not path.exists():
        raw=download('https://archive.ics.uci.edu/static/public/80/optical+recognition+of+handwritten+digits.zip')
        with zipfile.ZipFile(io.BytesIO(raw)) as z:cache(path,check(z.read('optdigits.tra'),HASH))
    a=np.loadtxt(io.BytesIO(check(path.read_bytes(),HASH)),delimiter=',')
    split=check((DATA/'split.csv').read_bytes(),SPLIT).decode().splitlines()
    rows=list(csv.DictReader(split))
    if set(r["part"] for r in rows)!={"train","test","val"}:raise ValueError("Part names")
    if sorted(int(r['id']) for r in rows)!=list(range(len(a))):raise ValueError('Incomplete partition')
    if not all(a[int(r['id']),64]==int(r['label']) for r in rows):raise ValueError('Label mismatch')
    ids=np.array([int(r['id']) for r in rows if r['part']==part])
    x=torch.tensor(a[ids,:64],dtype=torch.float32).reshape(-1,1,8,8)/16
    y=torch.tensor(a[ids,64],dtype=torch.long)
    return x,y,ids
def translate(x,dy=0,dx=0):
    """Positive dy moves down and positive dx moves right. Never wrap."""
    if x.ndim!=4:raise ValueError('Expect N,C,H,W')
    n,c,h,w=x.shape
    def index(k,delta):
        d=torch.as_tensor(delta,device=x.device)
        if d.dtype not in (torch.int8,torch.int16,torch.int32,torch.int64) or (d.ndim and d.shape!=(n,)):raise ValueError('Integer offsets only')
        pos=torch.arange(k,device=x.device)[None,:]-d.reshape(-1,1).expand(n,1)
        return pos.clamp(0,k-1).long(),(pos>=0)&(pos<k)
    r,ok=index(h,dy);s,good=index(w,dx)
    z=x.gather(2,r[:,None,:,None].expand(n,c,h,w))
    return torch.where((ok[:,:,None]&good[:,None,:])[:,None],z.gather(3,s[:,None,None,:].expand(n,c,h,w)),0)
def five(x):
    return dict(clean=x,left=translate(x,dx=-1),right=translate(x,dx=1),
                up=translate(x,dy=-1),down=translate(x,dy=1))
def shrink(x):
    if x.shape!=(10000,28,28) or x.dtype!=torch.uint8:raise ValueError('MNIST data mismatch')
    return torch.nn.functional.avg_pool2d(torch.nn.functional.pad(x[:,None].float()/255,(2,2,2,2)),4)
def decode(buf,expected,header):
    if hashlib.md5(buf).hexdigest()!=expected:raise ValueError('MNIST archive mismatch')
    data=gzip.decompress(buf)
    prefix=struct.pack('>'+len(header)*'I',*header)
    if not data.startswith(prefix) or len(data)!=len(prefix)+int(np.prod(header[1:])):raise ValueError('IDX length/header')
    return torch.from_numpy(np.frombuffer(data,dtype='uint8',offset=len(prefix)).copy())
def frozen(lock):
    lock=Path(lock)
    spec=json.loads(lock.read_text(encoding='utf8'))
    if spec.get('status')!='frozen' or not spec.get('weights') or not spec.get('choice'):raise ValueError('Freeze weights first')
    for name,sha in spec['weights'].items():check((lock.parent/name).read_bytes(),sha)
    return spec
def external(lock):
    """Only called after configuration and weights have been locked."""
    frozen(lock)
    def idx(file,expected,header):
        path=DATA/file
        buf=path.read_bytes() if path.exists() else download('https://ossci-datasets.s3.amazonaws.com/mnist/'+file)
        value=decode(buf,expected,header)
        if not path.exists():cache(path,buf)
        return value
    x=idx('t10k-images-idx3-ubyte.gz','9fb629c4189551a2d022fa330f9573f3',(2051,10000,28,28))
    y=idx('t10k-labels-idx1-ubyte.gz','ec29112dd5afa0611ce80d1b7f02629c',(2049,10000))
    if y.shape!=(10000,) or int(y.max())>9:raise ValueError('Label range')
    return shrink(x.view(-1,28,28)),y.long(),np.arange(len(y))
