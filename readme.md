# A-nanTa

**A research-first, event-driven, multi-asset trading intelligence project.**

A-nanTa มีเป้าหมายเพื่อสร้าง Universal Base Model สำหรับข้อมูลตลาดจาก MetaTrader 5 (MT5) แล้วปรับแต่งโมเดลให้เหมาะกับแต่ละสินทรัพย์ โดยให้ระบบวิเคราะห์ตลาด ทำนายผลลัพธ์ เรียนรู้กลยุทธ์ และจัดการพอร์ตแบบ Hybrid AI

> สถานะ: Requirements & research — ยังไม่มีโมเดลที่ฝึกสำเร็จ ระบบส่งคำสั่งซื้อขาย หรือผลการทดสอบที่ยืนยันแล้ว

## เป้าหมายและขอบเขต

- ใช้ Historical Tick Data จาก MT5 เป็นแหล่งข้อมูลหลัก ไม่ใช้ข่าวหรือ LLM วิเคราะห์ข่าว
- สร้าง Tick Bars และ Dollar Bars แบบ event-driven และหลายระดับ โดยตรวจสอบก่อนว่ามีข้อมูลปริมาณซื้อขายจริงเพียงพอสำหรับ Dollar Bars หรือไม่
- ใช้ raw market data ร่วมกับ quantitative features และ learned representations
- ฝึก Universal Base Model แล้ว fine-tune / adapt ให้แต่ละสินทรัพย์
- ใช้ Self-Supervised Pre-training, Supervised Multi-task Fine-tuning และ Reinforcement Learning
- ออกแบบ Autonomous Portfolio Agent ที่ทำงานภายใต้ Risk Engine แยกต่างหาก
- เป้าหมายการวิจัยเน้นผลตอบแทนสูง โดยมี Maximum Drawdown เบื้องต้น 20% จากจุดสูงสุดของ equity
- ใช้ Google Colab โดยมีงบเริ่มต้น 200 Compute Units; วัดการใช้จริงก่อนจัดสรร

## Proposed architecture

```mermaid
flowchart TD
  A[MT5 raw tick data] --> B[Data validation and event bars]
  B --> C[Hierarchical adaptive multi-scale features]
  C --> D[Universal market encoder]
  D --> E[Multi-task prediction heads]
  D --> F[Asset-specific adapters]
  F --> E
  E --> G[Portfolio policy / offline RL]
  G --> H[Independent risk engine]
  H --> I[Backtest and MT5 demo]
  I --> J[Feedback and candidate retraining]
  J --> K[Validation gate]
  K --> D
```

แผนภาพเป็นสถาปัตยกรรมเบื้องต้น ไม่ใช่ส่วนประกอบที่สร้างแล้ว การส่งคำสั่งเงินจริงอยู่เหนือขอบเขตของระยะแรก

## Project documentation

- [Roadmap.md](Roadmap.md) — ลำดับงาน เงื่อนไขผ่านแต่ละระยะ และข้อกำหนดที่ยังไม่สรุป
- [research.md](research.md) — ข้อสมมติทางวิจัย โมเดลที่ควรทดลอง แหล่งอ้างอิง และวิธีประเมิน
- [changlog.md](changlog.md) — ประวัติการเปลี่ยนแปลง (ชื่อไฟล์ตามที่เจ้าของโปรเจกต์กำหนด)

## Next step

ยืนยันความพร้อมของ Historical Tick Data, broker, รายชื่อสินทรัพย์ และเครื่องที่จะใช้รับข้อมูล/รัน inference ก่อนเริ่มสร้าง Data Pipeline

## Safety and reproducibility

- เริ่มด้วย historical backtest และ demo / paper trading เท่านั้น
- 20% เป็นขอบเขตความเสี่ยงเป้าหมาย ไม่ใช่การรับประกันว่าขาดทุนจริงจะไม่เกินค่านั้น
- กำไรในอดีตไม่รับประกันผลตอบแทนในอนาคต
- Repository เป็นสาธารณะ: ห้าม commit รหัสผ่าน MT5, API keys, ข้อมูลบัญชี หรือชุดข้อมูลที่ไม่มีสิทธิ์เผยแพร่
- บันทึก dataset version, model config, random seed, checkpoint และผลทดสอบให้ทำซ้ำได้
- Project license ยังไม่ได้รับการเลือก; ตรวจสอบเงื่อนไขของ code, model weights และข้อมูลก่อนนำมาใช้

