# A-nanTa

ระยะแรกฝึกและประเมินโมเดลกับ **US30 (`US30m`) เพียงสินทรัพย์เดียว** บน Exness ผ่าน MT5 (ข้อมูล Tick อยู่ที่ `US30m_MT5/` ช่วง `2026-01` ถึง `2026-12`) ความสามารถในการทำนายหลังหักต้นทุนยังต้องทดสอบ

- เก็บเวลา Bid, Ask และ flags จากข้อมูล Tick โดยไม่ใช้ข่าว
- ให้น้ำหนักตัวอย่างฝึกที่ใหม่กว่ามากขึ้นตามเวลาจริง โดยเริ่มทดลองให้ข้อมูลย้อนหลังทุก 90 วันมีน้ำหนักลดลงครึ่งหนึ่ง
- ฝึกบน Google Colab Pro ด้วย TPU ภายในงบ 200 compute units และทดสอบการรันบน Linux ที่ ThinkPad T14s Gen 1 AMD RAM 16 GB
- ตั้งเป้า Maximum Drawdown จาก equity ไม่เกิน 30% ในการทดสอบ ผลจริงอาจเกินเกณฑ์นี้ได้

ดู [แผนงาน](Roadmap.md) และ [บันทึกการวิจัย](research.md)

## [Notebook v7](A_nanTa_Colab.ipynb)

Forecast 5,299,880 พารามิเตอร์ ฝึก SSL 2 epochs และ supervised 10 epochs ส่วน Recurrent PPO 2,528,771 พารามิเตอร์ใช้ GRU 512 หน่วยและแยก Actor กับ Critic ฝึก 200 updates ต่อชุด ชุดละ 4 episodes ต่อ update และ BPTT 64 ขั้น

กด Run all เพื่อเริ่มหรือฝึกต่อใน `run_us30m_ppo128_v7` บน Drive รุ่นนี้ต้องฝึกใหม่จากต้นทางในครั้งแรก หากใช้ชุดทดสอบเดิมปรับโมเดลไปแล้ว ให้ใช้ข้อมูลอนาคตชุดใหม่สำหรับการประเมินขั้นสุดท้าย

Forecast ทำงานทุก 32 ticks และ PPO ทุก 128 ticks ระบบตรวจความเสี่ยงทุก tick เมื่อผ่านเกณฑ์จะได้ ZIP ที่มี Forecast.onnx และ A_nanTa.onnx ใช้ hidden และ hidden_next ขนาด [1, 512] ตาม interface.json ดู [วิธีทดสอบ](tests/README.md)

Notebook ปัจจุบันใช้บัญชีจำลอง US30c เริ่มต้น 1,000 USC ดู [รายละเอียดบัญชี Cent](docs/cent_account.md) และไฟล์ข้อมูลใน US30c_MT5
