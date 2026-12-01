"""Deterministic Task 5 ablation evaluation. Does not modify hw4.py or call an LLM."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import json, re
from bs4 import BeautifulSoup
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi
import hw4

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "public_test" / "corpus"
QUESTIONS = json.loads((ROOT / "public_test" / "questions.json").read_text())
GOLD = json.loads((ROOT / "public_test" / "ground_truth.json").read_text())

def words(s): return s.lower().split()

def financial_words(s):
    return hw4._tokens(s)

def flat_chunks(table_aware=False, structured=False):
    out=[]
    for p in sorted(CORPUS.glob("*.html")):
        html=p.read_text(); soup=BeautifulSoup(html,"lxml")
        if table_aware:
            for t in soup.find_all("table"): t.replace_with("\n"+hw4.table_to_text(str(t))+"\n")
        text=(soup.get_text(" ",strip=True) if not structured else "\n".join(
            x.get_text(" ",strip=True) for x in soup.find_all(["h1","h2","h3","p","li","table"])))
        h1=soup.find("h1"); company=(h1.get_text(" ",strip=True).split("(")[0].strip() if h1 else p.stem)
        typ="earnings_call" if "earnings" in text[:600].lower() and "call" in text[:600].lower() else ("research_report" if soup.find(class_="broker") else "annual_report")
        year=2025 if typ != "annual_report" else int(re.search(r"Annual Report (20\d{2})",text).group(1))
        units=[text] if not structured else [x.get_text(" ",strip=True) if x.name!="table" else hw4.table_to_text(str(x)) for x in soup.find_all(["h1","h2","h3","p","li","table"]) if x.get_text(" ",strip=True)]
        if not structured:
            splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=0)
            pieces = splitter.split_text(text)
            out.extend(Document(page_content=x, metadata={"source":p.name,"company":company,"fiscal_year":year,"doc_type":typ}) for x in pieces)
            continue
        buf=""
        for unit in units:
            if len(unit)>1500: pieces=[unit[i:i+1500] for i in range(0,len(unit),1500)]
            else: pieces=[unit]
            for piece in pieces:
                if buf and len(buf)+1+len(piece)>1500: out.append(Document(page_content=buf,metadata={"source":p.name,"company":company,"fiscal_year":year,"doc_type":typ}));buf=""
                buf=(buf+"\n"+piece).strip()
        if buf: out.append(Document(page_content=buf,metadata={"source":p.name,"company":company,"fiscal_year":year,"doc_type":typ}))
    return out

def simple_retrieve(chunks, question, filtered=False, financial=False):
    tokenize = financial_words if financial else words
    query = tokenize(question)
    tokenized = [tokenize(c.page_content) for c in chunks]
    scores = BM25Okapi(tokenized).get_scores(query)
    qco=hw4.parse_query(question) if filtered else None
    keys={hw4._company_key(x) for x in qco["companies"]} if qco else None
    ranked = sorted(((scores[i],i) for i in range(len(chunks)) if not keys or hw4._company_key(chunks[i].metadata.get("company","")) in keys), reverse=True)
    return [chunks[i] for _,i in ranked[:5]]

def evaluate(chunks, mode, filtered=False, financial=False, optimized=False):
    idx=hw4.build_index(chunks) if optimized else None
    ans=[]; hits=[]; rejected=[]
    for qid,q in QUESTIONS.items():
        r=hw4.retrieve(idx,q) if optimized else simple_retrieve(chunks,q,filtered,financial)
        if GOLD[qid]["evidence"]: ans.append(bool(r)); hits.append(hw4.retrieval_hit(r,GOLD[qid]))
        else: rejected.append(not r)
    return {"recall":sum(hits)/len(hits),"retention":sum(ans)/len(ans),"rejection":sum(rejected)/len(rejected)}

if __name__ == "__main__":
    configs=[
      ("B0 naive flat text BM25",flat_chunks(False,False),False,False,False),
      ("V1 table-to-text",flat_chunks(True,False),False,False,False),
      ("V2 structure-aware chunks",flat_chunks(True,True),False,False,False),
      ("V3 metadata filtering",flat_chunks(True,True),True,False,False),
      ("V4 financial tokenizer",flat_chunks(True,True),True,True,False),
      ("Final optimized system",[],False,False,True),
    ]
    for name,ch,fil,fin,opt in configs:
        if opt: ch=[c for p in CORPUS.glob("*.html") for c in hw4.chunk_document(p.name,p.read_text())]
        print(name, evaluate(ch,name,fil,fin,opt))
