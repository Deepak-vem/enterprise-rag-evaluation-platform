from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import unittest
from rag_eval import Retriever, chunk_text, grounding_score, precision_at_k, recall_at_k
class TestRag(unittest.TestCase):
    def test_chunk_overlap(self): self.assertEqual(len(chunk_text("a b c d e",3,1)),2)
    def test_retrieval(self):
        r=Retriever({"a":"remote work policy","b":"travel approval"})
        self.assertEqual(r.search("remote policy")[0].id,"a")
    def test_metrics(self):
        self.assertEqual(precision_at_k(["a","b"],{"a"},2),0.5)
        self.assertEqual(recall_at_k(["a","b"],{"a","c"},2),0.5)
        self.assertGreater(grounding_score("remote policy","remote work policy"),0.9)
if __name__=="__main__": unittest.main()
