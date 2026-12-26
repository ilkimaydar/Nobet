# Our runs
`python3 run_nobet_benchmarks.py --run NAME` starts one of them inside [`study/`](../study); `--dry` only prints its command. The minutes are those of our machine: Google Colab, high-memory runtime without a graphics processor: 8 virtual processors (AMD EPYC 7B12), 51 GB of memory, Python 3.13.

| name | what | minutes | command |
|---|---|---|---|
| DC-03 | RCAEval: alarms of 735 recordings | 7.1 | `` cd src/extraction; PYTHONPATH=.. python3 rcaeval.py OUT `` |
| DC-09 | RCAEval: services that stopped | 1.0 | not started alone: part of rcaeval.py |
| DC-12e | RCAEval: scores of three rankers at the page | 4.8 | not started alone: part of rcaeval.py |
| DC-D03 | OpenRCA 2.0 and INESC TEC: alarms, first half | 14.0 | `` cd src/extraction; python3 openrca2_inesc.py --jobs 8 --half dev --minutes 40 `` |
| DC-07 | the same, second half | 12.3 | `` cd src/extraction; python3 openrca2_inesc.py --jobs 8 --half sealed --minutes 75 `` |
| DC-12r | the same: scores of three rankers | 24.5 | `` cd src/extraction; python3 openrca2_inesc_scores.py ../../data/pages_openrca2_inesc.json --jobs 8 --minutes 85 `` |
| DC-40a | second test: alarms of AIOps 2025, Telecom, Market 1 and 2 | 57.7 | `` cd src/extraction; python3 run.py --jobs 8 --half all --history 300,1200 --sets a25,isp,market1,market2 `` |
| DC-40b | second test: alarms of the bank | 15.8 | `` cd src/extraction; python3 run.py --jobs 8 --half all --history 300,1200 --sets bank `` |
| DC-43 | second test: scores of three rankers | 60.1 | `` cd src/extraction; python3 second_test_scores.py ../../data/pages_second_test.json --jobs 8 --half all --sets a25,bank,isp,market1,market2 `` |
| DC-41 | second test: all hypotheses of plan E on its five systems | 28.0 | not started alone: an earlier form of the program, not contained; plan and result are stored |
| DC-47 | choice of the fixed rule and of the points, all systems | 9.6 | not started alone: an earlier form of the program, not contained |
| DC-48a | lists by the number of closed kinds, development systems | 10.6 | not started alone: an earlier form of the program with the same list |
| DC-48b | the same, systems of the second test | 6.2 | not started alone: an earlier form of the program with the same list |
| DC-57c | final program on the five systems of the second test | 5.8 | `` cd src/study; f() { for x in $1; do echo ../../data/alarms/$x.bin; done \| paste -sd,; }; s() { for x in $1; do sha256sum ../../data/alarms/$x.bin \| cut -c1-64; done \| paste -sd,; }; X='a25 bank isp market1 market2'; PYTHONPATH=.. python3 run_final.py --files $(f "$X") --shas $(s "$X") --raw ../../data/scores/second_test.bin,../../data/scores/a25.bin --parts kind,time,curve,left,noise --jobs $(nproc) --out ../../out/second_test `` |
| DC-57d | final program on RCAEval | 4.7 | `` cd src/study; f() { for x in $1; do echo ../../data/alarms/$x.bin; done \| paste -sd,; }; s() { for x in $1; do sha256sum ../../data/alarms/$x.bin \| cut -c1-64; done \| paste -sd,; }; X='rcaeval'; PYTHONPATH=.. python3 run_final.py --files $(f "$X") --shas $(s "$X") --raw ../../data/scores/development.bin --parts kind,time,curve,left,noise --jobs $(nproc) --out ../../out/rcaeval `` |
| DC-57e | final program on OpenRCA 2.0 and INESC TEC | 21.1 | `` cd src/study; f() { for x in $1; do echo ../../data/alarms/$x.bin; done \| paste -sd,; }; s() { for x in $1; do sha256sum ../../data/alarms/$x.bin \| cut -c1-64; done \| paste -sd,; }; X='openrca2_inesc_1 openrca2_inesc_2'; PYTHONPATH=.. python3 run_final.py --files $(f "$X") --shas $(s "$X") --raw ../../data/scores/development.bin --parts kind,time,curve,left,noise --jobs $(nproc) --out ../../out/openrca2_inesc `` |
| DC-58a | last test: AIOps 2026, first part | 62.3 | `` cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets net26p1 --history 300,1200 `` |
| DC-58b | last test: AIOps 2026, second part | 4.0 | `` cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets net26p2 --history 300,1200 `` |
| DC-58c | last test: AIOps 2026, third part | 10.2 | `` cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets net26p3 --history 300,1200 `` |
| DC-58d | last test: RCA100 and Sock Shop | 13.0 | `` cd src/extraction; python3 scores_too.py --jobs 8 --half all --sets sock23,rca100 --history 300,1200 `` |
| DC-G1 | last test: logistic regression, the rival named beforehand (its command needs the files that the other programs make; see study/README.md) | 17.2 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-G2 | last test: LambdaMART, alone and with our weights (its command needs the files that the other programs make; see study/README.md) | 24.6 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-G3 | last test: random forest on 27 facts (its command needs the files that the other programs make; see study/README.md) | 9.0 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-G4 | last test: boosted trees on histograms (27 facts) and LambdaMART on 18 facts (its command needs the files that the other programs make; see study/README.md) | 15.9 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-G5 | last test: random forest on 18 facts (its command needs the files that the other programs make; see study/README.md) | 4.8 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-S4 | learned rivals on the same facts and examples, systems of the second test (its command needs the files that the other programs make; see study/README.md) | 10.8 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-S5 | learned rivals on the same facts and examples, the two Train Ticket sets of RCAEval (its command needs the files that the other programs make; see study/README.md) | 31.4 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-S6 | learned rivals on the same facts and examples, Train Ticket of OpenRCA 2.0 (its command needs the files that the other programs make; see study/README.md) | 23.1 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-S7 | learned rivals on the same facts and examples, nine small systems, the slower learners (its command needs the files that the other programs make; see study/README.md) | 3.2 | `` cd src/rivals; python3 rivals_g.py ... `` |
| DC-S3 | a small language model reads three extracts of 85 pages | 26.1 | `` cd src/agent; python3 ask.py OUT.json `` |
| last-kind-time | last test, AIOps 2026: every kind once new, order of time (its command needs the alarm files of AIOps 2026, which src/extraction/scores_too.py makes from the public address) | 29.0 | `` cd src/study; PYTHONPATH=.. python3 run_final.py ... --parts kind,time --draws 10 --jobs 1 `` |
| last-left-noise | last test, AIOps 2026: causes left out, wrong causes (its command needs the alarm files of AIOps 2026, which src/extraction/scores_too.py makes from the public address) | 58.0 | `` cd src/study; PYTHONPATH=.. python3 run_final.py ... --parts left,noise --draws 10 --jobs 1 `` |
| last-curve | last test, AIOps 2026: growing records (its command needs the alarm files of AIOps 2026, which src/extraction/scores_too.py makes from the public address) | 115.0 | `` cd src/study; PYTHONPATH=.. python3 run_final.py ... --parts curve --draws 10 --jobs 1 `` |
| last-shops | last test, RCA100 and Sock Shop 2023: all parts | 5.0 | `` cd src/study; f() { for x in $1; do echo ../../data/alarms/$x.bin; done \| paste -sd,; }; s() { for x in $1; do sha256sum ../../data/alarms/$x.bin \| cut -c1-64; done \| paste -sd,; }; X='rca100 sock23'; PYTHONPATH=.. python3 run_final.py --files $(f "$X") --shas $(s "$X") --raw ../../data/scores/last_test.bin --parts kind,time,curve,left,noise --draws 10 --jobs $(nproc) --out ../../out/last_test `` |
| DC-50 | two larger language models read five extracts of the 150 first pages of the last test (on one NVIDIA A100 with 80 GB of memory) | 28.0 | not started alone: on such a machine, src/agent_large/job/agent_gpu.py in the folder that results/agent_large/README.md describes |
