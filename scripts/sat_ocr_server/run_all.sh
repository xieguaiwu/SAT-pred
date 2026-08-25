#!/bin/bash
# SAT 扫描卷批量转录驱动（串行，断点续跑）
export SAT_OCR_BASE=/opt/satpred/work
cd /opt/satpred
P=/opt/satpred/pdfs

python3 scripts/exam_worker.py "$P/0817hw/Reading only-机考SAT真题 2023年3月（只有阅读语法）【分享版】_扫描版.pdf" s2023-03
python3 scripts/exam_worker.py "$P/0818hw/Reading only-机考SAT真题 2023年5月（只有阅读语法）【分享版】_扫描版.pdf" s2023-05
python3 scripts/exam_worker.py "$P/0821hw/Reading only-机考SAT真题 2023年6⽉第1套（只有阅读语法）【分享版】_扫描版.pdf" s2023-06set1
python3 scripts/exam_worker.py "$P/0819hw/Reading only-2023年6⽉第2套【分享版】_扫描版.pdf" s2023-06set2
python3 scripts/exam_worker.py "$P/0820hw/Reading only-2023年6⽉第3套【分享版】_扫描版.pdf" s2023-06set3
python3 scripts/exam_worker.py "$P/0719hw/Reading only-2023年12月第一套【分享版】_扫描版.pdf" s2023-12
python3 scripts/exam_worker.py "$P/0821hw/course-test/Reading only-24年8月第六套【北美C】-对应网站24年8月第6套【分享版】_扫描版.pdf" s2024-08nac
python3 scripts/exam_worker.py "$P/0715hw/Reading only-25年5月第4套阅读语法【分享版】_扫描版.pdf" s2025-05
python3 scripts/exam_worker.py "$P/0728hw/2025年6月第1套/Reading only-2025年6月第1套亚太A（只有阅读语法，无数学）【分享版】【已去水印】_扫描版.pdf" s2025-06a
python3 scripts/exam_worker.py "$P/0728hw/2025年6月第2套/Reading only-2025年6月第2套（亚太B）【分享版】-已去水印_扫描版.pdf" s2025-06b
python3 scripts/exam_worker.py "$P/0717hw/Reading only-6月第3套（北美）题目【分享版】--已去水印_扫描版.pdf" najun-set3
echo "ALL_DONE" > /opt/satpred/work/DONE.flag
