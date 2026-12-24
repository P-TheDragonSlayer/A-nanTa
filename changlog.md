# ประวัติการเปลี่ยนแปลง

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
