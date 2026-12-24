# ประวัติการเปลี่ยนแปลง

## 2026-12-24 · v12.3

- ยกเลิก direct counterfactual regret ต่อ actor แต่คงหัวเสริม; ให้ผล zero สำหรับ no-fill ที่ยืนยันแล้ว
- ตรวจ exact factorized KL จาก behavior logits, ตัด profile likelihood เมื่อมีสถานะเดิม, ตัด actor/entropy gradient ระหว่าง warmup
- ตรวจ lot/action/ราคา/slippage และขนาด reward buffer ของ simulator; scope volatility ให้ตรง quote feed
- แก้ IC ให้ไม่รวม padding; ตรวจ finite state; canonicalize และล็อก holdout ที่ทับซ้อน
- batch projection/heads ของ PPO, KL-only candidate check, cache ready rollout index; A100 probe ตาม batch จริงและ conservative fallback
- คง model 19,060,319 พารามิเตอร์และช่วงข้อมูลเดิม ไม่ benchmark A100 หรือทดสอบกำไรจริง

## 2026-12-24 · v12.2

- แยก feed/GRU reset จาก terminal ของบัญชี ใช้ GAE ต่อเนื่องและส่งปิดปลายทุก rollout เพิ่ม training-only penalty เมื่อปิดไม่ครบ
- ตัด paired GRPO centering และ post-rollout perturb ตรวจ KL หลังอัปเดตและ freeze พารามิเตอร์จริง
- ตรวจลำดับ Tick ก่อน forward fill รักษาขอบแหล่งข้อมูลหลัง dedupe จำกัด fast span ตาม feed และ endpoint ร่วมกัน เพิ่ม holdout lock ข้ามรุ่น
- เพิ่ม BF16 cuDNN attention ที่มี compatibility probe บน A100, คง reference fallback, จำกัด HBM/cache และลดการโอน PPO กลับ host
- คงช่วงข้อมูลและ 19,060,319 พารามิเตอร์ แยก checkpoint v12.2 ไม่ได้ benchmark A100 หรือทดสอบกำไรจริง

## 2026-12-24 · v12.1

- ขยาย Forecast เป็น 8 ชั้น ขนาด 384 และ 12 heads เพิ่มขนาดเวกเตอร์ต่อดัชนีจาก 16 เป็น 64
- ปรับ ONNX และ PPO ให้ใช้ market_cache 438 ค่า รวมพารามิเตอร์ฝึก 19,060,319 ตัว
- แยกโฟลเดอร์ checkpoint ใหม่และคงค่าตั้งต้น RUN_TEST = False

## 2026-12-24 · v12.0

- เพิ่ม US500 และ USTEC เป็นข้อมูลประกอบการพยากรณ์ US30 รวม 72 ฟีเจอร์ข้ามดัชนี
- เพิ่มการซ่อนข้อมูลระหว่างฝึก การให้น้ำหนักดัชนีแบบปรับตามบริบท และการพยากรณ์ตลาด 6 ค่า
- แยก cache และ checkpoint ใหม่ ปรับอินพุต ONNX และเพิ่มข้อมูลอ้างอิงสำหรับตรวจบริบทสามตลาด

## 2026-12-24 · v11.0

- แยกช่วงเลือกโมเดล ปรับความน่าจะเป็น ฝึกตัวประมาณผลเทรด และรายงานผล
- เพิ่มฟีเจอร์โครงสร้างราคา 6 ค่า ผลประมาณซื้อขาย 2 ฝั่ง ความไม่แน่นอน และประวัติ Shadow
- คำนวณต้นทุนจากการจับคู่ใน Simulator และขยาย Opportunity Audit
- ใช้ checkpoint ใหม่เท่านั้น ปิดการทดสอบสุดท้ายเป็นค่าเริ่มต้น ดูวิธีอ่านผลใน [README](readme.md)

## 2026-12-23

- เปิดใช้ **Compounding equity-scaled integer sizing** (`compound=True`, `broker_max_units=2000`, ปรับขนาดจาก `equity` ปัจจุบันเท่านั้น ไม่ใช้ `peak` เพื่อกัน martingale) และคง `close_on_break=True` ไว้เป็นค่าเริ่มต้นปลอดภัยจนกว่าจะยืนยันค่า swap จริงจาก MT5
- ปรับ **Max Drawdown** จาก `20%` เป็น `30%` พร้อมอัปเดตเอกสารที่เกี่ยวข้อง (`readme.md`, `Roadmap.md`, `research.md`) และชุดทดสอบ `audit_simulator()`
- ปรับฟีเจอร์พอร์ต (`portfolio_names` / `portfolio()`) 19 ค่าให้เป็น scale-invariant ตาม `cap_units`, `equity` และ `peak` เพื่อให้ PPO เติบโตแบบทบต้นได้โดยไม่หลุดสเกล
- ลดความเสี่ยง reward-hacking และ gradient shock ที่ขอบ DD 30%: เปลี่ยน critic loss ใน `ppo_loss()` เป็น **Huber loss (`delta=10.0`)**, ลด `value_weight` จาก `0.5` เหลือ `0.25`, และสุ่มเริ่มต้น drawdown ให้ ~25% ของ episode ใน `collect()`
- เปลี่ยน histogram ใน `replay()` จาก fixed array เป็น `collections.Counter` และใช้ `cap_units` คำนวณ `tiny` เพื่อป้องกัน `IndexError` เมื่อขนาดพอร์ตโตเกิน `max_units` เริ่มต้น
- เปลี่ยนสินทรัพย์ระยะแรกของ A-nanTa จาก EUR/GBP (`EURGBPc`) มาเป็น **US30 (`US30m`)** เพียงสินทรัพย์เดียวบน Exness ผ่าน MT5
- อัปเดตเอกสารอ้างอิงชุดข้อมูล Tick ใน `US30m_MT5/` (`2026-01` ถึง `2026-12`)

## 2026-12-22

- กำหนดให้ระยะแรกของ A-nanTa ใช้ EUR/GBP (`EURGBPc`) เพียงคู่เดียวจาก Exness Standard Cent บน MT5
- เลื่อนการทดลองข้ามสินทรัพย์ไปภายหลัง เพิ่มขั้นตรวจข้อมูล Tick และต้นทุนก่อนฝึก
- กำหนดให้ข้อมูลใหม่มีอิทธิพลต่อการฝึกมากกว่าข้อมูลเก่า เริ่มทดลองด้วยครึ่งชีวิต 90 วัน และคงการประเมินผลแบบไม่ถ่วงตามเวลา
