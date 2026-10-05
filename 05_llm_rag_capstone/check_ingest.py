"""第一阶段离线验收：真实临时文件 + 固定预期结果，不下载模型。

测试实现不是练习区。核心待完成函数在 ingest.py；首次未填写时报错正常。
测试只验证本阶段数据契约，不评价检索质量、回答正确性或生产安全性。
"""

import copy
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from build_kb import main as build_kb
from ingest import chunk_document, load_documents, save_chunks


class IngestTests(unittest.TestCase):
    def test_load_nested_files_and_preserve_text(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "notes").mkdir()
            (root / "z.txt").write_text("  结尾仍有空格  ", encoding="utf-8")
            (root / "notes" / "a.MD").write_bytes(
                b"\xef\xbb\xbf" + "# 标题\r\n正文\r\n".encode("utf-8")
            )
            (root / "blank.txt").write_text(" \n\t", encoding="utf-8")
            (root / "ignore.bin").write_bytes(b"\xff\x00")
            documents = load_documents(root)
        self.assertEqual(documents, [
            {"source": "notes/a.MD", "text": "# 标题\n正文\n"},
            {"source": "z.txt", "text": "  结尾仍有空格  "},
        ])

    def test_empty_and_invalid_input_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(load_documents(root), [])
            with self.assertRaises(FileNotFoundError):
                load_documents(root / "missing")
            file_path = root / "one.txt"
            file_path.write_text("a", encoding="utf-8")
            with self.assertRaises(NotADirectoryError):
                load_documents(file_path)

    def test_decode_errors_are_not_hidden(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "broken.txt").write_bytes(b"\xff\xfe\xff")
            with self.assertRaises(UnicodeDecodeError):
                load_documents(root)

    def test_fixed_overlapping_windows_and_metadata(self):
        document = {"source": "notes/example.md", "text": "ABCDEFGHIJKL"}
        original = copy.deepcopy(document)
        chunks = chunk_document(document, chunk_size=5, chunk_overlap=2)
        expected_windows = [(0, 5, "ABCDE"), (3, 8, "DEFGH"),
                            (6, 11, "GHIJK"), (9, 12, "JKL")]
        expected = []
        for index, (start, end, text) in enumerate(expected_windows):
            expected.append({
                "chunk_id": "notes/example.md::" + str(index),
                "source": "notes/example.md",
                "chunk_index": index,
                "start_char": start,
                "end_char": end,
                "text": text,
            })
        self.assertEqual(chunks, expected)
        self.assertEqual(document, original, "切块不能改写原始文档。")

    def test_short_empty_and_exact_end(self):
        cases = [
            ("abc", 5, 2, ["abc"]),
            ("abcde", 5, 2, ["abcde"]),
            ("abcdefghi", 5, 1, ["abcde", "efghi"]),
            ("abcdefghij", 5, 0, ["abcde", "fghij"]),
            ("", 5, 2, []),
            (" \n\t", 5, 2, []),
        ]
        for text, size, overlap, expected in cases:
            with self.subTest(text=text, size=size, overlap=overlap):
                chunks = chunk_document({"source": "a.txt", "text": text}, size, overlap)
                self.assertEqual([chunk["text"] for chunk in chunks], expected)

    def test_unicode_whitespace_and_source_identity(self):
        text = " 甲乙\n丙丁戊己庚辛 "
        first = chunk_document({"source": "a/note.md", "text": text}, 4, 1)
        second = chunk_document({"source": "b/note.md", "text": text}, 4, 1)
        self.assertTrue(first)
        self.assertNotEqual(first[0]["chunk_id"], second[0]["chunk_id"])
        self.assertTrue(first[0]["text"].startswith(" "))
        self.assertTrue(first[-1]["text"].endswith(" "))
        for chunk in first:
            self.assertEqual(chunk["text"], text[chunk["start_char"]:chunk["end_char"]])

    def test_coverage_and_no_redundant_tail(self):
        for length in (1, 4, 5, 6, 9, 10, 12, 23):
            for overlap in (0, 1, 4):
                with self.subTest(length=length, overlap=overlap):
                    text = "abcdefghijklmnopqrstuvwxyz"[:length]
                    chunks = chunk_document({"source": "a.txt", "text": text}, 5, overlap)
                    self.assertTrue(chunks)
                    covered = set()
                    previous_start = None
                    for index, chunk in enumerate(chunks):
                        start, end = chunk["start_char"], chunk["end_char"]
                        self.assertEqual(chunk["chunk_index"], index)
                        self.assertEqual(start, index * (5 - overlap))
                        self.assertEqual(end, min(start + 5, length))
                        self.assertEqual(chunk["text"], text[start:end])
                        self.assertGreater(end, start)
                        if previous_start is not None:
                            self.assertGreater(start, previous_start)
                        previous_start = start
                        covered.update(range(start, end))
                        if index < len(chunks) - 1:
                            self.assertLess(end, length, "抵达文末就应停止，不能重复切尾部。")
                    self.assertEqual(covered, set(range(length)))
                    self.assertEqual(chunks[-1]["end_char"], length)

    def test_invalid_chunk_parameters(self):
        for size, overlap in ((0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)):
            with self.subTest(size=size, overlap=overlap):
                with self.assertRaises(ValueError):
                    chunk_document({"source": "a.txt", "text": ""}, size, overlap)

    def test_save_jsonl_creates_parent_and_overwrites(self):
        chunks = [{"chunk_id": "a.txt::0", "source": "a.txt", "chunk_index": 0,
                   "start_char": 0, "end_char": 3, "text": "中\n文"}]
        original = copy.deepcopy(chunks)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "processed" / "chunks.jsonl"
            self.assertIsNone(save_chunks(chunks, path))
            raw = path.read_text(encoding="utf-8")
            self.assertIn("中", raw)
            self.assertEqual([json.loads(line) for line in raw.splitlines()], chunks)
            save_chunks(chunks, path)
            self.assertEqual(path.read_text(encoding="utf-8"), raw)
            save_chunks([], path)
            self.assertEqual(path.read_text(encoding="utf-8"), "")
        self.assertEqual(chunks, original)

    def test_build_entry_joins_modules(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "raw"
            root.mkdir()
            (root / "b.txt").write_text("中文段落", encoding="utf-8")
            (root / "a.md").write_text("ABCDEFGHI", encoding="utf-8")
            output = Path(directory) / "processed" / "chunks.jsonl"
            with redirect_stdout(io.StringIO()):
                chunks = build_kb(root, output, chunk_size=5, chunk_overlap=1)
            self.assertEqual([c["text"] for c in chunks], ["ABCDE", "EFGHI", "中文段落"])
            self.assertEqual([c["chunk_id"] for c in chunks], ["a.md::0", "a.md::1", "b.txt::0"])
            saved = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(saved, chunks)

    def test_build_entry_reports_empty_corpus(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                build_kb(Path(directory), Path(directory) / "chunks.jsonl")


if __name__ == "__main__":
    print("检查第一阶段：读取、切块、来源位置与 JSONL；不加载任何模型。")
    unittest.main(verbosity=2, failfast=True)
