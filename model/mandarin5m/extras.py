"""Prepare sources other than Wikipedia, retaining attribution and group IDs."""
import bz2,gzip,hashlib,html,re,sys
import xml.etree.ElementTree as ET
from pathlib import Path
from zipfile import ZipFile
from opencc import OpenCC
root=Path(sys.argv[1])
cc=OpenCC('s2twp')
def checked(file,sha):
    path=root/file
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==sha
    return path
def split(provider,key):
    n=int(hashlib.sha256((provider+':'+key).encode()).hexdigest()[:8],16)%100
    return 'test' if n<8 else 'dev' if n<16 else 'train'
def emit(part,source,s):
    s=s.strip()
    if not 5<=len(s)<=108 or len(re.findall('[一-鿿]',s))<max(5,len(s)*.65):return
    if re.search(r'[\[\]{}<>|=/*@#\t�\n]|維基新聞|维基新闻|https?|\d{7}',s):return
    print(part,source,cc.convert(s),sep='\t',file=out)
out=(root/'extra.tsv').open('w')
with bz2.open(checked('cmn.bz2','aa78ac9fe4686e3a2b366251d5d1d4a84caa0b05b3a8a96aa4d833893b6171ed'),'rt') as f:
    for line in f:
        sid,_,s,author,*_=line.split('\t')
        if author!=r'\N':emit(split('tatoeba',author),'tatoeba:'+sid+':'+author,s)
with ZipFile(checked('gv.zip','9e16968df4093f202cade316ce9a0bbd0c76924080f6ba83654ab6bc6dfb2f95')) as arc:
    with arc.open('GlobalVoices.en-zht.zht') as stream:
        for group in ET.fromstring(arc.read('GlobalVoices.en-zht.xml')).iter('linkGrp'):
            doc=group.attrib['fromDoc']
            for link in group.findall('link'):
                s=next(stream).decode().strip()
                if s.endswith(('。','！','？','。」')):emit(split('globalvoices',doc),'globalvoices:'+doc,s)
            assert not next(stream).strip()
        assert not stream.read().strip()
archive=checked('news.bz2','70ce7a0b130f78fa81ce996c7189b6a3a923d4c7977a2cee24e565239468ba59')
for _, page in ET.iterparse(bz2.open(archive)):
    if not page.tag.endswith("}page"):
        continue
    if page.findtext("{*}ns") != "0":
        page.clear()
        continue
    rev = page.findtext("{*}revision/{*}id")
    text = page.findtext("{*}revision/{*}text") or ""
    page.clear()
    split = "dev" if int(rev) % 10 == 0 else "train"
    text = re.sub(r"<!--.*?-->|<ref\b[^>]*>.*?</ref>|\{\{[^{}]*\}\}", "", text, flags=re.S|re.I)
    text = re.sub(r"\[\[(?:[^][|]+\|)?([^][|:]+)\]\]", r"\1", html.unescape(text))
    used = 0
    for s in re.findall(r"[^。？！\n]+[。？！]", text):
        s = s.replace("'''","").replace("''","").strip()
        if not 14 <= len(s) <= 85 or len(re.findall("[一-鿿]",s)) < len(s)*0.78:
            continue
        if re.search(r"[\[\]{}<>|=/*@#\t�]|維基新聞|维基新闻|https?", s):
            continue
        emit(split,"wikinews:"+rev,s)
        used+=1
        if used==18:break
