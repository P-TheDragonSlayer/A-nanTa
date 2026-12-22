# A-nanTa — Roadmap

Last updated: 2026-12-22 (Asia/Bangkok)  
Status: **Research / Requirements**  
Legend: [x] ตกลงแนวทางแล้ว; [ ] งานที่ยังไม่เสร็จ

## 0. Requirements baseline

### Confirmed requirements

- [x] Hybrid AI: prediction, analysis, trading decisions และ learning from feedback
- [x] MT5 tick data เป็นแหล่งข้อมูลหลัก; ไม่ใช้ข่าว
- [x] Event-based Tick Bars และ Dollar Bars (Dollar Bars ขึ้นอยู่กับคุณภาพ real trade volume)
- [x] Universal Base Model พร้อม asset-specific adaptation
- [x] Hybrid learning: Self-Supervised, Supervised, Reinforcement Learning
- [x] Hybrid features: raw, quantitative, learned
- [x] Hierarchical Adaptive Multi-scale event bars
- [x] Multi-task prediction: return, direction, volatility, regime, distribution, uncertainty
- [x] Autonomous portfolio management พร้อม independent risk constraints
- [x] เน้นการวิจัยผลตอบแทนสูง; Maximum Drawdown เบื้องต้น 20%
- [x] งบฝึกเบื้องต้น 200 Colab Compute Units

### Design decisions pending

- [ ] Q12: มี tick history อยู่แล้วหรือไม่ และใช้ MT5 broker/server ใด
- [ ] รายชื่อสินทรัพย์เริ่มต้น, ความยาวประวัติ, สิทธิ์การใช้และเผยแพร่ข้อมูล
- [ ] คุณภาพ/ความครอบคลุม bid/ask, flags, last price, volume_real และ timezone
- [ ] จะใช้ real Dollar Bars ได้หรือไม่; หากไม่ได้ ให้ประเมินว่าจะใช้ tick/activity-based bars แทน หรือทดสอบ proxy ที่ติดป้ายชัดเจน
- [ ] นิยาม event thresholds, adaptation rule, feature set และ prediction horizons
- [ ] Hardware สำหรับ local collection/inference, ระบบปฏิบัติการ, ความต้องการด้าน latency
- [ ] Model backbone, parameter count, adapter method, training dataset size
- [ ] ประเภทบัญชี MT5, execution assumptions, fee/spread/slippage/swap
- [ ] Risk limits เพิ่มเติม เช่น exposure, leverage, position concentration, stop/kill-switch policy
- [ ] รอบ retraining, drift criteria และสิทธิ์อนุมัติ model promotion
- [ ] Project license และ dependency licenses

การให้โมเดลวิวัฒนาการอัตโนมัติยังไม่ได้ข้อสรุป: ข้อเสนอเบื้องต้นคือ periodic retraining ก่อน แล้วค่อยต่อยอดแบบ Champion–Challenger เมื่อมีหลักฐานเพียงพอ

## Phase 1 — Data collection and audit

- [ ] สร้าง MT5 tick exporter แบบ resumable และ incremental
- [ ] จัดการ UTC, millisecond timestamps, duplicate/event identity, gaps, out-of-order ticks
- [ ] ตรวจสอบ quote ticks แยกจาก trade ticks ผ่าน flags; ตรวจสอบ last/volume semantics ของ broker
- [ ] เก็บข้อมูลใน Parquet แยกตาม symbol/date พร้อม schema version และ manifest
- [ ] สำรวจข้อมูลก่อนเลือกขนาด dataset; ไม่เผยแพร่ raw broker data โดยไม่มีสิทธิ์
- [ ] วัด disk, RAM และความเร็วของ pipeline

**Exit gate:** มีชุดข้อมูลตัวอย่างที่ทำซ้ำได้, data quality report และหลักฐานว่า real Dollar Bars ทำได้หรือไม่

## Phase 2 — Event representation and baselines

- [ ] สร้าง Tick Bars และ multi-scale bar hierarchy แบบ causal
- [ ] เพิ่ม Dollar Bars เฉพาะเมื่อยืนยัน traded notional ได้
- [ ] ทดลอง adaptive thresholds จากข้อมูลที่เกิดขึ้นแล้วเท่านั้น
- [ ] ทำ feature schema: quote changes, mid-price, spread, elapsed time, returns, volatility, imbalance proxies
- [ ] ทำ normalization แบบ causal และ asset-aware; หลีกเลี่ยงการใช้สถิติจาก validation/test
- [ ] สร้าง naive/persistence, CPU tabular model และ GRU/TCN baselines
- [ ] ทำ chronological train/validation/test split พร้อม purge/embargo ตามช่วงเวลา label ที่ทับกัน

**Exit gate:** pipeline ผ่าน unit tests, ไม่พบ look-ahead ตาม test cases และมี baseline ที่รายงานผลนอกช่วงฝึก

## Phase 3 — Universal backbone pre-training

- [ ] ทดลอง Mamba / small causal Transformer / TCN backbone ภายใต้ input contract เดียวกัน
- [ ] ทดสอบ predictive หรือ masked-feature self-supervised objective ด้วย train data เท่านั้น
- [ ] ประเมินขนาดโมเดลจาก data throughput, VRAM, latency และ CU usage จริง
- [ ] บันทึก checkpoint, config, feature schema, seed และ dataset hash; รองรับ resume
- [ ] Test transfer ไปสินทรัพย์/ช่วงเวลาที่ hold out

**Exit gate:** เลือก backbone จาก empirical results เทียบ baseline ภายในงบ ไม่ใช้ชื่อเสียงหรือจำนวน parameters เป็นตัวตัดสิน

## Phase 4 — Multi-task fine-tuning and asset adaptation

- [ ] กำหนด causal label/horizon สำหรับ return, direction, volatility และ regime
- [ ] เรียนรู้ distribution/quantiles และประเมิน calibration ของ uncertainty
- [ ] ออกแบบ shared encoder และ prediction heads; ทดสอบ loss weighting/negative transfer
- [ ] เปรียบเทียบ frozen encoder + adapter กับ full fine-tuning ในขนาดที่งบรองรับ
- [ ] Walk-forward evaluation และ held-out asset evaluation

**Exit gate:** มีรายงาน generalization, calibration, latency และ performance เทียบ baseline โดยยังไม่อ้างว่าทำกำไรจริงได้

## Phase 5 — Portfolio policy and risk

- [ ] พัฒนา simulator ที่ใช้ bid/ask, spread, commission, slippage, swap, margin, fills และ contract specs ที่สอดคล้องกับ broker
- [ ] เริ่มจาก paper/backtest rule-based benchmark ก่อนการทดลอง RL
- [ ] เปรียบเทียบ PPO / recurrent PPO หรืออัลกอริทึมอื่นตาม action space
- [ ] ออกแบบ reward จาก net returns พร้อม risk/turnover penalties; ทดสอบอย่างไม่รั่วไหล
- [ ] แยก Risk Engine จาก policy: 20% maximum drawdown target, exposure limits, trading pause, manual emergency stop
- [ ] ทดสอบ missing data, connection failure, rejected orders และ adverse execution

**Exit gate:** ผลจำลองนอกช่วงฝึกที่ทำซ้ำได้ และ risk/failure tests ผ่าน; ไม่ใช่ใบอนุญาตรันเงินจริง

## Phase 6 — MT5 demo / shadow deployment

- [ ] แยก collector, feature service, inference, policy, risk checks, execution adapter และ monitoring
- [ ] เริ่ม shadow mode หรือ demo account เท่านั้น; ไม่ผูกเงินจริงเป็นค่าเริ่มต้น
- [ ] ตรวจวัด latency, data drift, execution differences, reconciliation และ out-of-sample metrics
- [ ] พัฒนาระบบ versioning/rollback และ audit logs

**Exit gate:** มี forward-test evidence, rollback procedure และ human review

## Phase 7 — Continual improvement (provisional)

- [ ] เริ่ม periodic offline retraining
- [ ] เก็บข้อมูล drift และ performance degradation
- [ ] ทดลอง Champion–Challenger evaluation; ห้ามเปลี่ยน active model จากการเรียนรู้สดโดยไม่ผ่าน validation
- [ ] พิจารณาความสามารถ adaptive retraining / strategy evolution หลังข้อกำหนดชัดเจน

## Colab resource policy

200 CU คือ budget เริ่มต้น ไม่ใช่จำนวนชั่วโมง GPU คงที่ ใช้ CPU สำหรับ data preparation และ baselines เมื่อเหมาะสม จัดสรร GPU เป็นรอบทดลองสั้น ๆ และปรับงบจาก measured throughput/CU พร้อมสำรองสำหรับ validation และ checkpoint recovery

No implementation, benchmark, or live deployment is claimed as completed.
