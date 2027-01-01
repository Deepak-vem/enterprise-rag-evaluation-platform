"""Core retrieval and evaluation utilities."""
from __future__ import annotations
import math, re
from collections import Counter
from dataclasses import dataclass

TOKEN=re.compile(r"[a-z0-9]+")
def tokenize(text:str)->list[str]: return TOKEN.findall(text.lower())
def chunk_text(text:str, size:int=80, overlap:int=15)->list[str]:
    if size<=0 or overlap<0 or overlap>=size: raise ValueError("invalid chunk settings")
    words=text.split(); chunks=[]; step=size-overlap
    for i in range(0,len(words),step):
        chunk=" ".join(words[i:i+size])
        if chunk: chunks.append(chunk)
        if i+size>=len(words): break
    return chunks
@dataclass(frozen=True)
class Passage: id:str; text:str; score:float
class Retriever:
    def __init__(self, documents:dict[str,str]):
        self.documents=documents
        self.df=Counter()
        for text in documents.values(): self.df.update(set(tokenize(text)))
    def search(self, query:str, top_k:int=3)->list[Passage]:
        q=Counter(tokenize(query)); n=max(len(self.documents),1); results=[]
        for doc_id,text in self.documents.items():
            tf=Counter(tokenize(text)); score=0.0
            for term,count in q.items():
                idf=math.log((n+1)/(self.df[term]+1))+1
                score+=count*tf.get(term,0)*idf
            if score: results.append(Passage(doc_id,text,round(score,4)))
        return sorted(results,key=lambda p:p.score,reverse=True)[:top_k]
def precision_at_k(retrieved:list[str], relevant:set[str], k:int)->float:
    return len(set(retrieved[:k])&relevant)/k if k else 0.0
def recall_at_k(retrieved:list[str], relevant:set[str], k:int)->float:
    return len(set(retrieved[:k])&relevant)/len(relevant) if relevant else 0.0
def grounding_score(answer:str, context:str)->float:
    a=set(tokenize(answer)); c=set(tokenize(context))
    return len(a&c)/len(a) if a else 0.0
