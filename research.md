# A-nanTa — Research Notes: 2026 Market Microstructure AI

วันที่ทบทวน: 22 ธันวาคม 2026 (Asia/Bangkok)  
สถานะ: **Research draft / ยังไม่ใช่ Architecture Decision**  
ขอบเขต: งานวิจัยและบทความปี 2026 ที่เกี่ยวข้องกับ event-based market data, universal representation, multi-task forecasting, transfer learning, RL และการประเมินผล ภาคนี้ไม่รวม LLM หรือข่าวเศรษฐกิจ

> เอกสารนี้แยกสิ่งที่งานวิจัยรายงาน (Evidence) ออกจากข้อเสนอสำหรับ A-nanTa (Hypothesis) อย่างชัดเจน ยังไม่ได้ฝึกโมเดล ไม่ได้ทดสอบกับข้อมูล MT5 ของเรา และไม่ได้สรุปแผนสร้างระบบขั้นสุดท้าย ไม่ควรนำตัวเลขของงานวิจัยจากตลาดอื่นมาคาดการณ์กำไรหรือความแม่นยำของโปรเจกต์โดยตรง

## 1. Research question

เราจะสร้าง Universal Market Encoder ขนาดกะทัดรัดที่เรียนรู้จาก MT5 tick events ของหลายสินทรัพย์และปรับใช้กับสินทรัพย์ใหม่ได้หรือไม่ จากนั้นใช้ representation ที่ได้เพื่อทำนายผลลัพธ์หลายแบบและฝึก agent ในตลาดจำลอง โดยเริ่มต้นจาก Colab 200 Compute Units (CU)

ขอบเขตที่เจ้าของโปรเจกต์เลือกไว้แล้ว: MT5 tick data; Tick Bars / Dollar Bars; hierarchical adaptive multi-scale; raw + quantitative + learned features; self-supervised + supervised + RL; multi-task prediction; autonomous portfolio management; independent risk control; maximum drawdown (MDD) เบื้องต้น 20%; ไม่ใช้ข่าว

**ขอบเขตระยะแรก (22 ธันวาคม 2026)** เลือก [Exness Standard Cent บน MT5](https://get.exness.help/hc/en-us/articles/360014560220-Account-type-suffixes) เฉพาะ EUR/GBP (`EURGBPc`) เพราะต้องการศึกษาคู่ที่มีความผันผวนย้อนหลังค่อนข้างต่ำ [ข้อมูลประกอบการเลือก](https://passive-fx.com/blog/volatility-based-position-sizing) ความผันผวนต่ำไม่ได้ยืนยันว่าทำนายทิศทางได้ง่าย ต้องวัดผลนอกช่วงฝึกหลังหักต้นทุนจาก Bid/Ask และ slippage

ข้อเสนอเรื่องหลายสินทรัพย์ในเอกสารนี้เป็นงานระยะถัดไป รอบแรกคำนวณ covariance ระหว่างคุณลักษณะของ EURGBPc ภายในแต่ละสายเท่านั้น

ยังต้องตรวจความครบถ้วนของประวัติ Tick ปริมาณซื้อขายจริง สเปรดเทียบกับระยะเคลื่อนไหว และอัตราการใช้ compute units บน TPU

## 2. Literature review ปี 2026

### 2.1 Foundation models สำหรับ microstructure และ finance

#### R01 — TradeFM: A Generative Foundation Model for Trade-flow and Market Microstructure

- Kawawa-Beaudan et al., 27 ก.พ. 2026, arXiv preprint v1. [Abstract](https://arxiv.org/abs/2602.23784) | [Full text, sections 5–7, appendix B](https://arxiv.org/html/2602.23784v1)
- **Evidence:** Transformer 524M พารามิเตอร์ ฝึกกับข้อมูล trade events จำนวนมากจากหุ้นกว่า 9,000 ตัว ใช้ตัวแทนที่ไม่ยึดกับระดับราคา, เวลาระหว่างเหตุการณ์ และการแปลงค่าปริมาณซื้อขายเป็น feature/token เพื่อเรียนรู้ร่วมกันหลายสินทรัพย์ จากนั้นประเมินการจำลองด้วยคุณสมบัติทางสถิติและการ transfer ข้ามตลาด
- **นำมาทดลอง:** normalize price changes/spread ให้เป็นสัดส่วน, encode elapsed time และชนิดเหตุการณ์, pretrain encoder เดียวข้ามหลาย symbol. เปรียบเทียบ continuous projection กับ discretization เมื่อข้อมูลพร้อม
- **ข้อจำกัด:** ข้อมูล trade messages ของตลาดหุ้นไม่เท่ากับ MT5 quote ticks. ไม่ควรสร้าง order book/ปริมาณซื้อขายขึ้นเองแล้วตีความเป็นข้อมูลจริง และเราไม่มีเหตุผลให้ลอกขนาด 524M

#### R02 — M3: A State-Event Generative Foundation Model for Market Microstructure Dynamics

- Zhang et al., 2026, arXiv; อ่าน **v3 ปรับปรุง 18 ธ.ค. 2026**. [Abstract](https://arxiv.org/abs/2608.19227v3) | [Full text, Methods และ Fine-Tuning section](https://arxiv.org/html/2608.19227v3)
- **Evidence:** pretrain เพื่อสร้างลำดับ order events โดยมี initial LOB state เป็นเงื่อนไข จากนั้นทดลอง fine-tune ด้วย LoRA และ MLP เพื่อพยากรณ์ผลตอบแทนและ realized volatility หลาย horizon. ผู้วิจัยรายงานว่าการปรับ adapter ร่วมกับ prediction head ดีกว่าฝึกเฉพาะ head ใน preliminary experiment
- **นำมาทดลอง:** แยก pretraining backbone ออกจาก downstream heads; ใช้ event/state representation, เปรียบเทียบ frozen encoder + head, adapter tuning และ full fine-tune
- **ข้อจำกัด:** LOB และ order events จากตลาดหุ้นจีนมีข้อมูลลึกกว่าฟีด MT5 ทั่วไป จึงยืม training design ได้แต่ไม่อ้างว่า pretrained weights หรือ matching engine ใช้แทน broker simulator ได้

#### R03 — EXAONE Finance 1.0: An Attention-free Time Series Foundation Model for Financial Time Series

- Lee et al. (LG AI Research), technical report 2026, v2 7 ก.ย. [Abstract](https://arxiv.org/abs/2609.04239v2) | [Full text, §§4–5](https://arxiv.org/html/2609.04239v2)
- **Evidence:** ใช้ causal 1D convolution สำหรับมิติเวลา และ group-aware MLP สำหรับผสมหลายตัวแปรแทน full attention; มี missingness mask และ multi-quantile prediction ใน forward pass เดียว. ฉบับ v2 ระบุการ pretrain บน **synthetic** corpus ที่ออกแบบให้สะท้อนลักษณะตลาดการเงินและ synthetic ทั่วไป ไม่ใช่ข้อมูลตลาดจริงทั้งหมด
- **นำมาทดลอง:** compact causal CNN/TCN + group mixer เป็น baseline ที่จริงจังสำหรับ A-nanTa, mask ข้อมูลขาดหาย, direct multi-horizon quantile head. ประเมินผลจาก real MT5 data เป็นหลัก
- **ข้อจำกัด:** synthetic-to-real transfer บน benchmark ไม่ยืนยันประสิทธิภาพกับ adaptive quote bars ของเรา; ผลงานนี้ไม่ใช่หลักฐานว่าต้องใช้ attention-free หรือใช้ weights ได้ตามต้องการ

#### R04 — KiT: A Foundation Model for Financial Time-Series Forecasting using Diffusion Transformers

- Zhang & Li, 28 ก.ย. 2026, arXiv preprint v1. [Abstract](https://arxiv.org/abs/2609.34507) | [Full text, §3 และ appendix](https://arxiv.org/html/2609.34507v1)
- **Evidence:** ใช้ conditional flow matching สร้างชุดเส้นทาง OHLCV อนาคตจาก context โดยฝึกกับข้อมูลแท่งเทียนหลายตลาด/หลายความละเอียด; ผลงานรายงาน mean return RankIC 0.057 เทียบกับ volatility RankIC 0.66 ในชุดทดลองของผู้วิจัย ตัวเลขชี้ให้เห็นว่าหน้าที่สองแบบมีความยากแตกต่างกันใน benchmark นี้
- **นำมาทดลอง:** พิจารณา conditional path generation สำหรับ stress testing และ distribution forecasting หลัง baseline แบบ quantile พร้อมแล้ว; ใช้ relative OHLC representation และ objective ที่ไม่บังคับ forecast แบบ point estimate เท่านั้น
- **ข้อจำกัด:** เป็น candle-domain ไม่ใช่ market quote flow โดยตรง; generative sampling เพิ่ม inference cost. ไม่ควรเป็นโมเดลแรกสำหรับงบ 200 CU; code/weights และ license ต้องตรวจสอบแยกก่อนนำเข้า

### 2.2 Efficient architecture, multi-scale representation และ SSL

#### R05 — Mamba-3: Improved Sequence Modeling using State Space Principles

- Lahoti et al., ICLR 2026, [Conference proceedings](https://proceedings.iclr.cc/paper_files/paper/2026/hash/8abd2043b71a074278d5f687947bff9c-Abstract-Conference.html) | [Preprint](https://arxiv.org/abs/2603.15569) | [บทความอธิบายจากผู้พัฒนา 17 มี.ค. 2026](https://www.together.ai/blog/mamba-3)
- **Evidence:** SSM recurrence ถูกปรับให้มีความสามารถในการติดตาม state ดีขึ้น ใช้ complex-valued update และ MIMO variant โดยเน้นประสิทธิภาพ inference และการบีบอัด context เป็น state
- **นำมาทดลอง:** เปรียบเทียบ Mamba-2/Mamba-3 block ที่เริ่มจาก random initialization กับ compact convolution และ Transformer. Event stream ต้องมี elapsed-time feature เพราะ index ที่เพิ่มขึ้นหนึ่งตำแหน่งอาจหมายถึงระยะเวลาจริงต่างกันมาก
- **ข้อจำกัด:** ผลหลักเป็น sequence/language benchmark ไม่ใช่ Forex. Mamba-3 อาจมี kernel/software requirements ที่ทำให้ไม่คุ้มบน Colab GPU ที่ได้รับ ต้องวัดการติดตั้ง เวลา และ memory จริง

#### R06 — SISSEL: Scale independent self-supervised representation learning for multivariate time series

- Cao, Guo & Chen, Information Fusion, Vol. 133, ก.ย. 2026, Article 104307. [Article/abstract](https://www.sciencedirect.com/science/article/abs/pii/S1566253526001867) | [DOI](https://doi.org/10.1016/j.inffus.2026.104307) | [Code](https://github.com/caozhongbjtu/SISSEL)
- **Evidence:** ฝึก autoencoders แยกตาม scale แล้วรวม representation ภายหลัง; ใช้ branch สำหรับข้อมูลที่ถูก mask และปรับน้ำหนัก loss ตามการเรียนรู้แต่ละ scale
- **นำมาทดลอง:** แยก scale-specific projection/pooling ก่อน fusion เพื่อไม่ให้ micro-scale กลบ macro-scale. ทดสอบ scale-balanced loss และ auxiliary masked reconstruction และ compare กับ shared encoder ทุก scale
- **ข้อจำกัด:** multi-scale ของงานนี้ไม่ใช่ adaptive tick/dollar bars ที่มี timestamp ไม่สม่ำเสมอ ต้องทำ as-of alignment เองและวัดความสัมพันธ์จริง

#### R07 — CITRAS-FM: Tiny Time Series Foundation Model for Covariate-Informed Zero-Shot Forecasting

- Yamaguchi et al., 2026, v2 10 ก.ค., ระบุว่า accepted to EUSIPCO 2026. [Paper](https://arxiv.org/abs/2606.10798v2)
- **Evidence:** patch-based decoder Transformer ขนาด 7M parameters รองรับหลายตัวแปรและ covariates; ผู้วิจัยรายงาน latency CPU ต่ำกว่า 0.1 วินาทีในเงื่อนไขการทดลองของตน
- **นำมาทดลอง:** ใช้โมเดลระดับไม่กี่ล้านพารามิเตอร์เป็นจุดตั้งต้นที่สมเหตุสมผลก่อนขยาย; known-future covariates ใช้ได้เฉพาะสิ่งรู้จริงล่วงหน้า เช่น เวลา/วัน หรือ planned horizon ไม่ใช่ราคาหรือ spread จริงในอนาคต
- **ข้อจำกัด:** benchmark ทั่วไป ไม่ยืนยันว่า 7M เพียงพอสำหรับโจทย์เรา และ CPU latency จากอีกเครื่องไม่ใช่ latency ของเครื่องเจ้าของโปรเจกต์

#### R08 — Scale-aware masked pretraining (หลักฐานเสริม)

- Chen et al., Scale-Aware Pretraining of Time Series Foundation Models via Multi-Patch Token Alignment and Hybrid Masking, indexed 2026 preprint. [Paper identifier](https://arxiv.org/abs/2608.20005)
- **Evidence จากบทคัดย่อที่จัดทำดัชนี:** ใช้ patch-size เป็นตัวแทน scale ร่วมกับ cross-scale alignment และ masking ทั้งแบบสุ่มและเป็นช่วง
- **การใช้งาน:** เป็นแนวคิดเสริมสำหรับ ablation เรื่อง scale embedding และ random/block mask เท่านั้น
- **ข้อจำกัด:** ไม่สามารถเปิดฉบับต้นทางเต็มได้ในรอบค้นคว้านี้ จึงไม่ใช้ตัวเลขประสิทธิภาพหรือกำหนด hyperparameter จากงานนี้; R06 เป็นหลักฐานหลักในหัวข้อ multi-scale SSL

### 2.3 หลักฐานโดยตรงกับ FX, ticks และ event bars

#### R09 — Assessing cross-currency predictability in forex markets: Insights from limit order book data

- Petrova, Vilhelmsson & Nordén, International Journal of Forecasting, Vol. 42(3), ก.ค.–ก.ย. 2026 (DOI ออกปี 2025/early version). [Publisher](https://www.sciencedirect.com/science/article/pii/S0169207025001281) | [DOI](https://doi.org/10.1016/j.ijforecast.2025.12.007) | [Reproduction code](https://github.com/yanapetrova/FX_Order-Book)
- **Evidence:** ศึกษาหลายคู่เงินและ horizon 1 นาทีถึง 1 ชั่วโมง พบ predictability โดยรวมต่ำ และการเพิ่มตัวแปรจากคู่เงินอื่นให้ประโยชน์จำกัดในชุดข้อมูลนั้น; สัญญาณ microstructure บางตัวมีประโยชน์ช่วงสั้น. Publisher ระบุว่าผลตัวเลขได้รับการทำซ้ำโดย Editor-in-Chief
- **นำมาทดลอง:** ฝึก shared weights ข้าม asset ได้ แต่ไม่จำเป็นต้องป้อนทุก symbol เข้าโมเดลพร้อมกัน. ทดสอบ related-pairs context เทียบ single-asset context และ random/no-change baseline
- **ข้อจำกัด:** งานมีข้อมูล LOB; เราอาจมีเพียง quote ticks. อย่าเรียก signed quote change ว่า actual order flow

#### R10 — When, Not Which Way: Move-Occurrence Predictability, Directional Efficiency, and Regime-Adaptive Clustering in Foreign-Exchange Tick Data

- Harry & Andrew Larkin, มิ.ย. 2026, SSRN working paper. [SSRN identifier](https://ssrn.com/abstract=6919443)
- **Evidence จาก indexed abstract:** EUR/USD tick quotes; การจำแนกว่าจะเกิดการเคลื่อนที่ถึงเกณฑ์ให้ AUC นอกช่วงฝึก 0.846 ขณะที่ direction อยู่ไม่เกิน 0.53. การเลือกจุดเริ่มต้นย้อนหลังทำให้ direction AUC สูงลวง; การจำลองที่รวม spread ไม่ได้แสดงกำไรจาก occurrence signal โดยอัตโนมัติ
- **นำมาทดลอง:** แยก move occurrence, direction และ volatility ออกจากกัน, บันทึก decision timestamp ที่เลือกได้จริงโดยไม่อาศัยอนาคต และใช้งาน spread จริงในการประเมิน
- **ข้อจำกัด:** working paper ไม่ใช่หลักฐานทั่วไป; ผู้เขียนเปิดเผยว่ามี AI ช่วยในการทำงาน. อ่านข้อมูลจากผลดัชนีบทคัดย่อได้ แต่ direct full text เปิดไม่สำเร็จในรอบนี้

#### R11 — A Frequency-Controlled Comparison of Tick- and Minute-Based Information Bars for Cryptocurrency Markets

- Fayyaz et al., indexed 2026 preprint. [Paper identifier](https://arxiv.org/abs/2608.26158)
- **Evidence จาก indexed abstract:** ทดสอบ event/information bars จาก raw trade ticks เทียบข้อมูลระดับนาทีบน BTCUSDT perpetual; ผลขึ้นกับชนิด bar และจำนวน bars ที่ถูกสร้าง การเปรียบเทียบแบบ matched frequency เปลี่ยนข้อสรุปบางส่วน
- **นำมาทดลอง:** เปรียบเทียบ time bars, tick bars และ true dollar bars โดย match จำนวน bars ต่อวัน/ช่วงเวลาโดยประมาณ (calibrate บน train เท่านั้น) รวมถึงรายงานแบบ unmatched เพื่อไม่ให้ sampling density เป็น confound. ตรวจ distribution ของ bar duration, returns, ACF, tail behavior และ gaps ต่อ regime
- **ข้อจำกัด:** ตลาดคริปโตมี actual trade volume; MT5 FX อาจไม่มี ไม่ย้าย threshold หรือผลสถิติมาใช้ตรง ๆ และยังไม่ได้เปิด full text ฉบับต้นทาง

#### R12 — High-frequency volatility forecasting of currency pairs using machine learning: a tick-by-tick bid-ask framework

- Mungani, BUSE institutional repository, มิ.ย. 2026. [Repository abstract](https://ir.buse.ac.zw/items/deeb38e3-8dcf-47f7-a3f8-e473b6f13709)
- **Evidence:** ใช้ EUR/USD quote data และ features เช่น mid-price, lagged returns, spread, time-of-day เพื่อทำนาย realized volatility ในอนาคต 50 ticks
- **นำมาทดลอง:** ให้ quote-based volatility head มี baseline ง่าย ๆ เพราะประเมินได้จาก MT5 quotes โดยไม่ต้องมี executed trade size
- **ข้อจำกัด:** เป็นงานใน institutional repository ข้อมูลช่วงเวลาสั้น ไม่ใช่หลักฐานว่า generalize ทุก asset หรือได้รับ peer review

### 2.4 RL, risk และ validation

#### R13 — PPO-HRAP: Proximal Policy Optimization with a Hybrid Regime-Aware Policy for Risk-Controlled Trading

- Kien & Huynh, 1 ต.ค. 2026, arXiv preprint v1. [Paper](https://arxiv.org/abs/2610.01325)
- **Evidence:** ผสม portfolio state, regime-aware prior, PPO และ reward ที่คำนึงถึง return, drawdown increase และ turnover. ผลหลักอยู่บน SPY พร้อมหลาย seed; ผู้วิจัยระบุ turnover สูง และ cross-asset evidence จำกัด
- **นำมาทดลอง:** RL agent ควรเห็น portfolio state, uncertainty และ market regime; compare reward penalties และ rule-based policy ใน simulator. ไม่ใช้ VIX/ข้อมูลภายนอกโดยอัตโนมัติ เพราะอยู่นอก source scope ของเรา
- **ข้อจำกัด:** ETF backtest ไม่ได้พิสูจน์ FX tick data หรือ risk limit 20%. Reward penalty ไม่ใช่การบังคับข้อจำกัดความเสี่ยงจริง

#### R14 — Offline constrained policy optimization with safe anchoring

- Hou et al., Neural Networks, Vol. 201, ก.ย. 2026, Article 108865. [Publisher](https://www.sciencedirect.com/science/article/abs/pii/S0893608026003266) | [DOI](https://doi.org/10.1016/j.neunet.2026.108865)
- **Evidence:** constrained offline RL พร้อม behavior regularization และการจำกัด policy ให้อยู่บริเวณ action ที่รองรับด้วยข้อมูลพฤติกรรมเดิม; การทดลองเป็น safety simulation benchmarks
- **นำมาทดลอง:** แยก hard constraints จาก reward; หากต่อไปมี logged behavior trajectories ที่เพียงพอ ค่อยประเมิน conservative offline policy learning/regularization. แนวคิดไม่อนุญาตนโยบายใหม่เลือก action นอก distribution โดยไม่มีหลักฐาน
- **ข้อจำกัด:** ไม่ใช่งานตลาดการเงินและไม่รับประกัน MDD; ห้ามอ้าง theoretical guarantee ของ benchmark ไปยัง FX broker

#### R15 — FinVerse: Toward More Realistic Evaluation for Financial Time-Series Forecasting

- Lee et al., arXiv v3, 23 ต.ค. 2026. [Paper](https://arxiv.org/abs/2608.03259v3)
- **Evidence:** benchmark ครอบคลุม financial series จำนวนมาก; เปรียบเทียบ 43 foundation models โดยรวมการประเมินทิศทาง การจัดอันดับ และผล portfolio แทนการดู point error เพียงอย่างเดียว. Model rankings มี correlation เพียง 0.43 กับ GIFT-Eval ตามรายงาน
- **นำมาทดลอง:** วัด prediction accuracy, probability calibration และผลหลัง transaction cost แยกกัน. เปรียบเทียบตาม asset/regime และไม่เลือก backbone จาก forecasting leaderboard ทั่วไปอย่างเดียว

#### R16 — Pretrained Time-Series Foundation Models for Financial Return Forecasting

- Noguer I Alonso & Pereira Franklin, มิ.ย. 2026, arXiv. [Paper](https://arxiv.org/abs/2606.27100)
- **Evidence:** งานทดสอบบนหุ้นสหรัฐ 5 ตัวแบบ rolling origin; pretrained models ชนะ neural baseline หลายกรณี แต่ประโยชน์เมื่อเทียบ random walk มีน้อยและพบ statistical significance เพียงบางกรณี
- **นำมาทดลอง:** naive/random-walk baseline, rolling out-of-sample, equal context และ compute budget, uncertainty ของผลประเมิน. หาก encoder ไม่ชนะ baseline ที่ต้นทุนต่ำ ให้ทบทวน data/labels ก่อนเพิ่มขนาดโมเดล

## 3. บทสังเคราะห์: candidate architecture (สมมติฐาน ไม่ใช่ข้อยุติ)

```mermaid
flowchart TD
    A[MT5 quote / trade ticks] --> B[Audit + causal event bar builder]
    B --> C1[Fine-scale stream]
    B --> C2[Medium-scale stream]
    B --> C3[Coarse-scale stream]
    C1 --> D[Scale-aware projections + local temporal blocks]
    C2 --> D
    C3 --> D
    D --> E[As-of multi-scale fusion]
    E --> F[Universal sequence encoder]
    F --> G[Asset adaptation]
    G --> H[Multi-task probabilistic predictions]
    H --> I[Portfolio policy in historical replay simulator]
    I --> J[Independent risk rules and demo validation]
```

### 3.1 Market input contract

| กลุ่ม | ตัวแปรตัวอย่าง | ข้อกำหนด |
|---|---|---|
| Raw | bid, ask, time_msc, flags, last/volume_real เมื่อมีจริง | เก็บแยก raw source ไม่ทิ้ง provenance |
| Relative price | mid=(bid+ask)/2, log(mid/previous_mid), (ask-bid)/mid | dimensionless, validate bad quotes/zero prices |
| Event activity | elapsed milliseconds, tick count, bar duration, up/down quote imbalance | quote imbalance ไม่ใช่ trade-side imbalance |
| Bar features | relative OHLC, range, realized variance, spread summary | ใช้ bar เมื่อปิดแล้วเท่านั้น; mark stale scale |
| Asset/scale metadata | symbol group, bar type, threshold, age, mask | asset embedding optional; unknown asset รองรับได้ |
| Quantitative | lagged returns, rolling volatility, fractional differencing | เปรียบเทียบกับ raw-only; fit/select จาก train |
| Real volume | traded quantity, contractual unit, converted notional | optional, บันทึก missing mask; ห้ามสร้าง real volume ปลอม |

MT5 platform references (background technical documentation ไม่อ้างว่าเผยแพร่ในปี 2026): [MqlTick fields](https://www.mql5.com/en/docs/constants/structures/mqltick), [copy_ticks_range](https://www.mql5.com/en/docs/python_metatrader5/mt5copyticksrange_py), [Forex tick volume](https://www.metatrader5.com/en/terminal/help/indicators/volume_indicators).

Dollar Bars จริงเกิดเมื่อ accumulated traded notional ถึง threshold; ต้องตรวจความหมายของ volume_real/last/flags, contract multiplier และ currency conversion ณ เวลานั้น. ถ้า feed มีเฉพาะ bid/ask quote events และ tick count ให้คง Tick Bars / candidate activity-based bars แยกชื่อ อย่าเอา midprice × count ไปเรียกว่า USD turnover.

### 3.2 Event synchronization

- เก็บ timestamp จริงควบคู่ event index; ความยาว 100 events ไม่เท่ากับ 100 วินาที
- adaptive threshold คำนวณจากข้อมูลถึงเวลาที่เริ่ม bar เท่านั้นและ freeze ระหว่าง bar; fallback เมื่อ warm-up ไม่พอ
- สำหรับ decision time T ใช้แต่ละ scale/asset เฉพาะ bar ที่ close_time <= T; ให้ mask, age และ stale-time เพื่อบอกว่าข้อมูล coarse scale ล่าสุดเก่าแค่ไหน
- ไม่ forward-fill ราคาอนาคต ห้ามเลือก anchor ด้วย future price move แล้วทำนายย้อนกลับ
- ทดสอบ scale hierarchy แบบ fixed thresholds ก่อน adaptive; เปรียบเทียบจำนวน events, coverage และ cost เพื่อควบคุม confounding

### 3.3 Backbone candidates ที่ควร benchmark

| Candidate | งานที่สนับสนุน | เหตุผลเลือกทดลอง | ข้อเสีย/ความเสี่ยง |
|---|---|---|---|
| B0 GRU/TCN | baseline ทั่วไป; R03/R16 สนับสนุนการเปรียบเทียบโมเดลง่าย | ประหยัดและ debug ง่าย | context ยาว/การผสม cross-scale อาจจำกัด |
| B1 Causal CNN + group-aware mixer | R03, R06 | ผสมเวลาและ features ด้วย cost กะทัดรัด | อาจสูญเสีย dependency ระยะไกล |
| B2 Small causal patch Transformer | R01, R02, R07 | การเรียนรู้ context และ transfer | memory เพิ่มตาม context; overfit |
| B3 Mamba-2 / Mamba-3 encoder | R05 (architecture evidence ไม่ใช่ Forex evidence) | compact recurrent state สำหรับ stream | GPU kernels, latency จริงและ input missingness |
| B4 Hybrid local TCN + SSM / limited attention | synthesis จาก R03/R05/R06 | ใช้ local features และ long context | ความซับซ้อน; ทดสอบหลัง B0–B3 เท่านั้น |
| B5 Generative diffusion / flow matching | R04 | distribution/path simulation | sampling overhead; defer |

**ข้อเสนอเริ่มต้น:** benchmark B0–B3 ก่อน ไม่กำหนดว่าต้องเป็น Hybrid. กรอบเล็กระดับประมาณ 2–10M พารามิเตอร์เป็นเพียง experimental search space, ไม่ใช่ผลวัดหรือ requirement ตายตัว. ตัวอย่าง configuration เพื่อเริ่มเทียบ: width 128/192, 4–6 blocks, history 128/256/512 closed event tokens ต่อ scale (ปรับตาม VRAM), ใช้ input contract, splits และ loss เดียวกัน. นับ parameters และ FLOPs จริงก่อนฝึก; เลือกโมเดลจาก quality-per-CU, calibration, latency และ held-out performance

## 4. วิธีฝึกที่เสนอให้ทดลอง

### การถ่วงน้ำหนักตามความใหม่ของข้อมูล (Recency weighting)

ทุกครั้งที่ฝึกหรือฝึกซ้ำ ให้ตัวอย่างใหม่มีอิทธิพลต่อ loss มากกว่าตัวอย่างเก่า โดยไม่ตัดข้อมูลเก่าออกเพราะอายุเพียงอย่างเดียว

1. ในแต่ละรอบ walk-forward ให้ T เป็นเวลาสิ้นสุดช่วงฝึกของรอบนั้น ใช้เฉพาะตัวอย่างที่ทราบผลเป้าหมายครบภายใน T และผ่านการกันช่วงข้อมูลทับซ้อน ห้ามอิงวันปัจจุบันของเครื่องหรือวันสุดท้ายของชุดทดสอบ
2. ให้ t เป็นเวลาตัดสินใจที่ปลายหน้าต่างข้อมูล คำนวณอายุ d จากเวลาที่ผ่านไปจริงระหว่าง t กับ T ในหน่วยวัน UTC รวมเศษวัน ใช้เวลาแทนจำนวนแท่งเพราะ Tick Bar แต่ละแท่งกินเวลาไม่เท่ากัน
3. คำนวณน้ำหนักดิบ `w = 2^(-d / H)` เริ่มทดลองด้วยครึ่งชีวิต H = 90 วัน ตัวอย่างอายุ 0, 90 และ 180 วันมีน้ำหนัก 1, 0.5 และ 0.25 ตามลำดับ ค่านี้เป็นข้อเสนอเริ่มต้น หากปรับ H ให้ใช้เฉพาะ validation ก่อนตรึงค่าเพื่อทดสอบ
4. หารน้ำหนักด้วยค่าเฉลี่ยน้ำหนักของตัวอย่างฝึกที่ใช้ได้ในรอบนั้น แล้วคูณกับ loss รายตัวอย่างก่อนหาค่าเฉลี่ยใน batch แยกจากน้ำหนักระหว่างงานและช่วงพยากรณ์ หลีกเลี่ยงการสุ่มข้อมูลซ้ำตามน้ำหนักเดียวกัน
5. ประเมิน validation และ test โดยไม่ถ่วงตามความใหม่ รายงานผลหลังต้นทุนและ Maximum Drawdown ตามลำดับเวลาจริง

### Stage A — Data quality and simple baselines

1. Audit per-symbol quote/trade flags, zero/missing real volume, time gaps, crossed quotes, duplicates ที่ตรวจได้จริง, market closures และ feed changes.
2. สร้าง point-in-time feature/label pipeline พร้อม unit tests ที่ตรวจว่า feature timestamp ไม่เกิน decision timestamp.
3. Baseline: no-change/zero-return, historical class prevalence, lagged volatility estimate/EWMA, logistic/LightGBM สำหรับ direction/occurrence, GRU/TCN แบบ supervised; ใช้ baseline ที่มี time budget เทียบกัน.
4. ก่อน pretrain ทำ pilot เพื่อรู้ bytes ต่อ sample, batches/sec, GPU memory, CU ต่อรอบ และทดสอบ resume checkpoint.

### Stage B — Self-supervised universal pretraining

ฝึกจากข้อมูลหลาย asset โดยใช้ shared weights และ event-time sequences. งานวิจัย R01/R02 สนับสนุน next-event objective, R06 สนับสนุน scale-aware masked representation. ไม่ต้องสร้าง Label ด้วยมนุษย์ แต่ label/targets มาจากข้อมูลในอดีตที่ถูกจัดเรียงอย่างถูกต้อง

ทดสอบ objectives แยกกันก่อนรวม:

- **Causal predictive loss:** จาก context ทำนาย next-patch returns, spread change, duration/activity; continuous values ใช้ robust loss เช่น Huber หรือ quantile loss; event flags ใช้ classification loss เฉพาะข้อมูลที่ observable.
- **Masked feature/patch reconstruction:** mask ช่วง context ที่สิ้นสุดก่อน decision time; คำนวณ loss เฉพาะตำแหน่ง masked และ observed target. หากใช้ bidirectional encoder สำหรับ pretraining ต้องสร้าง causal downstream inference ที่ไม่เห็นอนาคต.
- **Cross-scale alignment (optional):** align latent features ของ scales ที่ครอบคลุมช่วงเวลาเดียวกันและปิดแล้ว โดยใช้ paired observations ที่ causal; preserve scale-specific variation ด้วย auxiliary prediction/reconstruction. ตรวจ collapsed representations และทำ ablation.
- **Multi-asset transfer:** sample หลาย symbol/regime อย่างสมดุล ไม่ให้ asset ที่มี tick มากที่สุดครอบ gradient; hold out บาง asset; asset-ID dropout/UNK เป็น candidate เพื่อทดสอบการไม่จำ symbol.

Candidate combined loss (ไม่ใช่สูตรจาก paper ใดโดยตรง):

```text
L_pre = λ_pred * L_next_patch
      + λ_mask * L_masked_context
      + λ_align * L_cross_scale_alignment
```

ตั้ง λ_align=0 ใน baseline และเปิดทีละ objective เพื่อพิสูจน์ incremental benefit. ใช้ train split เท่านั้นสำหรับ SSL รวมถึง fit normalization/tokenizer; ห้าม pretrain บนช่วง test แม้ไม่ได้ใช้ labels. ทดสอบ SSL เทียบ supervised from scratch ด้วยงบ/ข้อมูลที่ควบคุมได้

### Stage C — Supervised multi-task learning และ asset adaptation

Decision time อยู่ที่การปิด bar ที่รู้ได้จริง ให้ H เป็นชุด horizon ใน event units เช่น 1/4/16 closed base bars เป็นตัวอย่าง ต้องรายงานระยะเวลา wall-clock ที่เกิดขึ้นจริงด้วยและกำหนดก่อนทดลอง

| Head | Label definition | Candidate objective / metric |
|---|---|---|
| Return | log(mid_at_horizon / mid_at_decision) | Huber/MAE; IC |
| Direction | up/down/flat จาก threshold ที่กำหนดด้วย past info | CE/Brier; balanced accuracy, macro-F1; class prevalence |
| Volatility | realized variance ของ returns ในอนาคตตาม H | log-variance loss, QLIKE, calibration |
| Market regime | นิยามที่ตรวจสอบได้: current regime จาก past-only features หรือ future-regime target ที่แยกชื่อ | CE; confusion matrix, regime-transition quality |
| Return distribution | quantiles เช่น 0.1/0.5/0.9 | pinball loss, quantile crossing, interval coverage, CRPS ถ้าประเมิน distribution ได้ |
| Uncertainty | แยก predictive spread ออกจาก model uncertainty | calibration บน validation; ensemble disagreement เมื่อมีงบ |

Move-occurrence/head เสริมสามารถพิจารณาหลัง R10; label ต้องกำหนดที่ timestamp ที่เลือกได้ล่วงหน้า เช่น การแตะ barrier ภายใน horizon ไม่ใช่เลือกย้อนหลังเฉพาะช่วงที่เกิด move

ใช้ shared backbone + per-task/horizon heads, ทดสอบ single-task vs multi-task และ loss weighting ที่ normalize ตาม task scale; หากเกิด negative transfer ให้แยก head/adapter หรือปรับ weights. ไม่ถือว่า uncertainty head รับรองความเสี่ยงได้: quantile interval อธิบายความไม่แน่นอนของผลลัพธ์, model/epistemic uncertainty ยังต้องมี proxy ที่ตรวจสอบต่างหาก.

Asset-specific experiments:
1. Universal head zero-shot บน asset holdout
2. Frozen encoder + small head
3. Adapter/LoRA หรือ scale-specific lightweight modules ตาม layers ที่เหมาะ
4. Full fine-tune ถ้า validation และ CU support
5. เปรียบเทียบจาก scratch บนข้อมูล/compute เท่ากัน

เก็บทั้ง base checkpoint และ asset adapter แยกเวอร์ชัน; fit/calibrate เฉพาะข้อมูลก่อนวันทดสอบ

### Stage D — Policy learning ใน simulator

เริ่มจาก encoder/predictions ที่ freeze และ predictable historical replay. ไม่ให้ agent เห็น future bar/ราคาจริงหลัง action; use outputs ที่เป็น out-of-fold/point-in-time และหลีกเลี่ยง in-sample predictions จาก encoder ที่ฝึกเห็นช่วงเดียวกันสำหรับ RL policy

- State: market representation, probability forecasts, uncertainty, inventory/exposure, equity, drawdown, transaction cost state, market-data age
- Action: target position/exposure ในกรอบที่ simulator อนุญาต; แยก risk engine ที่แปลง/จำกัด action ก่อน simulated execution
- Reward candidates: net change in equity หลัง commission/spread/slippage/swap, penalty จาก drawdown increase และ turnover (ระวัง double-count cost ที่หักแล้ว). ตั้ง reward weights และขอบเขตบน train/validation เท่านั้น
- Baseline policy: no-trade และ deterministic rule/reference policy ใน simulator. เปรียบเทียบ PPO/Recurrent PPO เมื่อมี simulator ที่ generate on-policy trajectories ได้; SAC/TD3 เป็น alternatives ถ้า action space ต่อเนื่องและ simulator พร้อม
- **Terminology:** PPO แบบโต้ตอบกับ historical replay environment คือ on-policy learning ภายใน simulation ไม่ใช่ strict offline RL ที่เรียนจาก fixed logged behavior trajectories. Strict offline RL/behavior regularization ควรศึกษาเมื่อมี dataset state/action/reward/transition ที่เหมาะสมจริง (R14)
- 20% MDD คือ preliminary design constraint เทียบ running equity high-water mark; reward penalty อย่างเดียวไม่ใช่ hard risk limit. ระบบต้องหยุดเพิ่ม exposure ตาม rule เมื่อขีดจำกัดถูกแตะ, แยก emergency stop/connection failure handling และจำลอง gaps ที่ทำให้ขาดทุนเกิน 20% ได้
- ไม่ exploratory learning บน real-money account; ผล replay ไม่ใช่หลักฐานเพียงพอสำหรับ real deployment

## 5. เทคนิคลด compute และ experiment budget

200 CU เป็นข้อจำกัดจริง แต่ไม่สามารถแปลงเป็น GPU-hours คงที่ได้จนกว่าจะทราบ GPU และ rate ณ session นั้น ([Colab FAQ — technical background](https://research.google.com/colaboratory/faq.html)).

ลำดับทดลองที่เสนอ:

| Experiment | เปรียบเทียบ | เกณฑ์ที่ต้องบันทึก |
|---|---|---|
| E0 | raw tick audit + bar builder บน CPU | coverage, quality, memory, duration distribution |
| E1 | time/tick/dollar-if-valid + naive/CPU baseline | matched frequency, prediction metrics, runtime |
| E2 | B0–B3 compact supervised pilots | train/val performance, peak VRAM, samples/sec, observed CU |
| E3 | next-patch vs masking vs combined SSL + no-pretrain | transfer, ablation, calibration, train-time cost |
| E4 | frozen vs adapter vs full fine-tune | held-out asset generalization, memory, CU |
| E5 | reference policy vs RL in same simulator | net performance, MDD, turnover, failure stress |
| E6 | walk-forward and demo/shadow replay | robustness, latency, model drift |

เครื่องมือฝึกที่ต้องพิจารณา: mixed precision (BF16 เฉพาะ hardware รองรับ, FP16/FP32 alternatives), gradient accumulation สำหรับ effective batch ที่ใหญ่กว่า VRAM, early stopping บน validation, checkpoint + resume (model/optimizer/scheduler/RNG/data split cursor), streaming sharded Parquet, profiling และ deterministic test where possible. เทคนิคเหล่านี้เป็น engineering practice ที่เสนอ ไม่ได้อ้างว่าคิดค้นปี 2026. อย่าเลือก Mamba-3 เพียงเพราะใหม่ ให้ทดสอบ kernel/CUDA compatibility และ measured throughput ก่อน

จัดสรร CU แบบ stage-gate: วัด cost ของ pilot จริงก่อน reserve budget สำหรับ evaluation; ไม่เริ่ม large sweep/full pretraining โดยไม่ทราบ feasibility. ยังไม่ตัดสินใจจำนวน CU ต่อ stage หรือ parameters ขั้นสุดท้าย

## 6. Evaluation protocol — สำคัญเท่ากับโมเดล

1. Split ทั้งหมดด้วยเวลาเดียวกันข้าม assets: train → validation → locked test; walk-forward windows ภายหลัง. Purge labels ที่ overlap split และ embargo ตาม horizon; ไม่ normalize/tokenize จากข้อมูลอนาคต
2. กำหนด event anchor/labelling ก่อนดู outcome; ไม่เลือกเฉพาะสัญญาณที่ hindsight ทราบแล้ว. R10 เป็นคำเตือนโดยเฉพาะ
3. Baselines: zero returns/random walk, class prior, EWMA volatility, linear/LightGBM, supervised GRU/TCN; same inputs, horizons และ cost protocol
4. รายงาน distribution/calibration และ point forecast; prediction IC/RankIC ไม่ได้เท่ากับ net P&L. R15/R16 สนับสนุนการประเมินหลายมิติ
5. Portfolio simulation ใช้ bid/ask ที่ tradable, delay, rejected fills, fees, swap/margin, contract spec, spread widening และ slippage ตาม assumptions ที่ประกาศ; no-fill และ stress conditions. ห้ามใช้ mid-price เป็น execution price ทั้งสองฝั่งโดยไม่ระบุ approximation
6. Drawdown จาก peak equity, tail losses, net return, Sharpe/Sortino/Calmar, trade count, turnover, exposure, per-regime results; report cost stress และ multiple seeds/block-bootstrap confidence intervals. ไม่ optimize test metric ซ้ำ
7. Hold out asset families / periods / brokers เมื่อข้อมูลเพียงพอ; วัด calibration drift และ compare periodic retraining กับ fixed model แบบ point-in-time
8. แยก model validation, risk tests, demo forward testing และ human approval; 20% MDD ไม่รับประกัน loss จริงว่าจะไม่เกิน

## 7. Decision log สำหรับรอบวิจัยนี้

- หลักฐานที่ตรงที่สุดกับ Universal Event Encoder: R01 TradeFM และ R02 M3 แต่ data modality ของเราต่างจาก equity orders
- หลักฐานสำหรับโมเดลประหยัด: R03, R05, R07. ไม่มีหลักฐานพอให้เลือก architecture เดียวก่อน pilot
- หลักฐานสำหรับ multi-scale/SSL: R06; R08 เป็น indexed-abstract-only lead
- หลักฐาน FX โดยตรง: R09–R10, R12; R11 สนับสนุนการควบคุม sample frequency แต่เป็น crypto
- หลักฐานสำหรับ agent: R13, R14 แนะนำ reward/risk separation และ cautious policy learning แต่ไม่ได้รับรองการทำกำไร
- ไม่เลือกโมเดล pretrained ขนาดใหญ่หรือ news LLM เป็นแกนหลักในเวลานี้; ยังอนุญาตให้ทดสอบ pretrained time-series baseline เมื่อ license/data suitability ผ่าน
- สำหรับรุ่นแรก ข้อเสนอคือ compact encoder + multi-task heads + simulator policy ที่ฝึกแยกจาก risk control; เริ่มจาก simple baselines, ขยาย model เมื่อ evidence สนับสนุน
- ยังไม่มี benchmark ของ A-nanTa, ยังไม่ได้ใช้ CU หรือ commit โค้ด training. การตัดสินใจสุดท้ายรอ data audit และข้อกำหนดของเจ้าของโปรเจกต์

## 8. Scope and source quality

การค้นรอบนี้เป็น targeted literature review ไม่ใช่ systematic review ที่ครอบคลุมทุกฐานข้อมูล งาน arXiv/SSRN ส่วนใหญ่เป็น preprints หรือ reports; peer-reviewed journal articles มีน้ำหนักต่างจาก indexed abstract. R08/R10/R11 ระบุข้อจำกัดการเข้าถึงไว้แล้ว. ใช้ versions ที่ตรวจสอบได้ถึง 22 ธันวาคม 2026, แยกข้อมูลจาก publication/issue ที่ลงปี 2026 แม้ DOI เกิดก่อนหน้า. ลิงก์ code, models และ weights ไม่ได้หมายความว่ามีสิทธิ์ commercial use; ตรวจ license, dataset terms และ dependency compatibility ก่อนนำมาใช้จริง.

คำเตือน: การวิจัยต่อกับข้อมูล broker จริงต้องระวังเงื่อนไขการเผยแพร่ข้อมูลและห้ามบันทึก secrets ลง public GitHub. ผลงานตลาดอื่นหรือการทดสอบย้อนหลังไม่สามารถยืนยันการทำกำไรในอนาคตได้.

## 9. การเพิ่มข้อมูลทางคณิตศาสตร์ให้ A-nanTa รุ่นแรก

**อัปเดต 22 ธันวาคม 2026** ส่วนนี้บันทึกแนวทางที่เลือกหลังการทบทวนงานวิจัยในข้อ 1–8 สำหรับรุ่นแรกใช้ Causal TCN และ Causal Transformer ต่อกัน ฝึกด้วย JAX/Flax บน Colab TPU และตั้งเป้ารัน inference ด้วย CPU บน ThinkPad T14s Gen 1 AMD RAM 16 GB ยังไม่มีผลทดสอบบนเครื่องจริง

### 9.1 ข้อมูลเข้าและการรวมผล

เมื่อ Tick Bar ระดับละเอียดปิดที่เวลา T ให้เลือกแท่งล่าสุดที่ปิดแล้วของแต่ละระดับตามข้อ 3.2 ใช้ Tick Bars สามระดับ และเปิด Dollar Bars อีกสามระดับเมื่อยืนยันมูลค่าซื้อขายจริงได้เท่านั้น เก็บเวลาปิด อายุข้อมูล และ mask ของแต่ละสายไว้เสมอ

ใช้ข้อมูลเดิม 24 ค่าต่อแท่ง เพิ่ม 8 ค่าตามตารางเป็น **32 ค่าต่อแท่ง** สำหรับการทดลองแรก ตัวเลขนี้เป็นข้อเสนอเริ่มต้นในกรอบ 32–48 ค่า ส่วน covariance ข้ามสินทรัพย์คำนวณแยกครั้งเดียวต่อเวลาตัดสินใจ

| เทคนิค | ค่าที่เพิ่มต่อแท่ง | วิธีคำนวณที่เสนอ |
|---|---:|---|
| Shannon entropy | 1 | แบ่งการเปลี่ยนแปลง mid-price เป็นลง คงที่ ขึ้น แล้วคำนวณ −Σ p log(p) / log(3) จากสัดส่วนย้อนหลัง ข้ามกลุ่มที่ p เป็นศูนย์ |
| Hurst exponent | 1 | ใช้ detrended fluctuation analysis บน log returns หลายขนาดหน้าต่าง ประมาณความชันในสเกล log–log เฉพาะเมื่อมีข้อมูลเพียงพอ เก็บเป็นค่าประมาณความต่อเนื่องของอนุกรม |
| Wavelet decomposition | 3 | ใช้ Haar แบบย้อนหลังสามระดับ เก็บสัดส่วนพลังงานของ detail coefficients แต่ละระดับ ห้ามเติมข้อมูลจากอนาคตที่ขอบหน้าต่าง |
| Wasserstein distance | 2 | คำนวณ W1 แยกสำหรับ log returns และ relative spread เปรียบเทียบหน้าต่างล่าสุดกับช่วงก่อนหน้าที่ไม่ทับกัน ใช้สเกลอ้างอิงเดียวกันทั้งสองช่วง |
| Mahalanobis distance | 1 | วัดความผิดปกติของเวกเตอร์ return, spread, volatility และ duration เทียบค่าเฉลี่ยและ covariance ของช่วงก่อนแท่งปัจจุบัน ใช้ shrinkage และแก้ระบบสมการแทนการกลับเมทริกซ์โดยตรง |

**เทคนิคที่ 6 — Multivariate covariance** สร้างผลตอบแทนของแต่ละสินทรัพย์บนช่วงเวลาเดียวกันด้วยราคาล่าสุดที่ทราบ ณ ขอบช่วง กรองราคาค้างและช่วงขาดหายก่อนประมาณ covariance แบบ [Ledoit–Wolf](https://scikit-learn.org/stable/modules/generated/sklearn.covariance.LedoitWolf.html) เก็บลำดับสินทรัพย์และ mask ให้ตรงกับเมทริกซ์ ส่งให้ส่วนจัดการพอร์ตและ Risk Engine เพื่อประเมินความเสี่ยงร่วมผ่าน wᵀΣw โดย w คือสัดส่วนการถือครองที่แปลงเป็นหน่วยอ้างอิงเดียวกัน หากมีเพียงสินทรัพย์เดียวให้ใช้ความแปรปรวนของสินทรัพย์นั้น

### 9.2 เส้นทางข้อมูลและการฝึก

1. CPU ประมวลผลข้อมูลย้อนหลังเป็นช่วง เก็บสถานะหน้าต่างข้ามไฟล์ และใช้ฟังก์ชันเดียวกันเมื่อรับข้อมูลสด คำนวณ Hurst และ covariance เป็นรอบตามความถี่ที่วัดบนเครื่องได้ พร้อมเก็บเวลาที่คำนวณล่าสุด
2. ใช้ mask แยกค่าที่คำนวณไม่ได้ออกจากศูนย์จริง เช่น ช่วงเริ่มต้น หน้าต่างที่ไม่มีความแปรปรวน หรือเมทริกซ์ที่ไม่เสถียร กำหนดหน้าต่างและตัวปรับสเกลจากชุดฝึกเท่านั้น
3. ป้อนข้อมูลรูป [batch, 512, streams, 32] พร้อม mask และเวลาเข้า TCN แล้วรวมหลายระดับตามเวลา ส่งต่อให้ Causal Transformer 6 ชั้น 8 attention heads เพื่อสร้างเวกเตอร์ 256 มิติ ขนาด batch เริ่มทดลองที่ 128 และปรับตามหน่วยความจำ TPU
4. ฝึกทำนายช่วงถัดไปและกู้คืนข้อมูลที่ปิดบัง เมื่อปิดบังข้อมูลดิบ ให้ปิดบังหรือคำนวณ features ที่อนุมานคำตอบได้ใหม่ด้วย จากนั้นฝึกหัวทำนายทั้งหกกลุ่มตามข้อ 4 และส่งผลพร้อมสถานะพอร์ตให้ Recurrent PPO ในตลาดจำลอง
5. คง Risk Engine แยกจากโมเดล ใช้ drawdown 20% เป็นเกณฑ์เบื้องต้นตามข้อ 4 ระยะ D ค่า entropy, Hurst และระยะทางทางสถิติเป็นข้อมูลประกอบ ไม่มีค่าใดสั่งเปิดสถานะโดยลำพัง

### 9.3 วิธีตรวจสอบก่อนใช้งาน

- ตัดข้อมูลหลังเวลา T แล้วคำนวณซ้ำ ผลทุกค่าถึง T ต้องตรงกับการประมวลผลทั้งชุดภายในค่าคลาดเคลื่อนที่กำหนด
- ตรวจว่าแต่ละสายรวมได้ 32 ค่า โดยไม่นับ mask และ covariance ซ้ำ ทดสอบแท่งปิดไม่พร้อมกัน ราคาคงที่ ข้อมูลขาด และการโหลดสถานะต่อจาก checkpoint
- วัดเวลาเตรียม features และ inference ทั้งระบบที่ p50/p95 พร้อม RAM สูงสุดบน Linux บันทึก CU ที่ใช้จริงบน TPU และประเมินผลนอกช่วงฝึกหลังหักต้นทุน
- ยังไม่รวม Topological Data Analysis และ Riemannian Geometry ในรุ่นแรก ขนาดโมเดล ความเร็ว และงบ 200 CU ยังเป็นค่าประเมินจนกว่าจะวัดจริง

## 10. คณิตศาสตร์ 10 สาขาสำหรับ A-nanTa

ส่วนนี้ขยายขอบเขตงานวิจัยให้ครบทั้ง 10 สาขา ตัวเลข 6 ในข้อ 9 หมายถึงจำนวนเทคนิคคำนวณที่เลือกใช้ในแบบร่างรุ่นแรก เทคนิคหนึ่งอาจใช้หลายสาขา และบางสาขาทำงานที่หัวทำนายหรือระดับพอร์ต จึงไม่จำเป็นต้องเพิ่มช่องข้อมูลให้ทุกแท่ง

**วิธีอ่าน** คำว่า “รุ่นแรก” หมายถึงแบบที่เสนอไว้ ยังไม่ได้พัฒนา ส่วน “ศึกษาเพิ่ม” เป็นสมมติฐานที่ต้องตรวจสอบกับข้อมูล MT5 ก่อนเปลี่ยนแบบจำลอง

### 10.1 พีชคณิตเชิงเส้น (Linear Algebra) — รุ่นแรก

- จัดผลตอบแทนของหลายสินทรัพย์เป็นเมทริกซ์ที่แต่ละแถวมีช่วงเวลาเดียวกัน ใช้ Ledoit–Wolf shrinkage ประมาณเมทริกซ์ความแปรปรวนร่วม Σ เพื่อคำนวณความแปรปรวนพอร์ต wᵀΣw ตามข้อ 9.1
- ภายในแต่ละสาย ใช้เมทริกซ์ความแปรปรวนร่วมของเวกเตอร์คุณลักษณะย้อนหลังคำนวณระยะ Mahalanobis ของแท่งล่าสุด เมทริกซ์นี้มีแกนเป็นคุณลักษณะ ส่วนเมทริกซ์พอร์ตมีแกนเป็นสินทรัพย์ จึงต้องประมาณแยกกัน
- ตรวจลำดับสินทรัพย์ หน่วย ความสมมาตร และความเสถียรของการแก้ระบบสมการ ส่งค่า mask เมื่อข้อมูลไม่พอ

### 10.2 ทฤษฎีความน่าจะเป็น (Probability Theory) — รุ่นแรก

- หัว Direction ให้ความน่าจะเป็นขึ้น ทรงตัว และลงในแต่ละระยะ ผลรวมต้องเท่ากับหนึ่ง ส่วนหัว Distribution ให้ควอนไทล์ผลตอบแทน เช่น 10%, 50% และ 90%
- ฝึกด้วย cross-entropy และ pinball loss ตามลำดับ ประเมิน Brier score และสัดส่วนผลจริงที่ตกในช่วงควอนไทล์ 10–90% ซึ่งมีเป้าหมายครอบคลุม 80% ตรวจแยกตามสินทรัพย์และช่วงตลาด
- ช่วงคาดการณ์กว้างสะท้อนการกระจายของผลลัพธ์ การวัดความไม่แน่นอนของพารามิเตอร์ต้องอาศัยวิธีเพิ่มเติม เช่น ข้อ 10.10

### 10.3 ทฤษฎีสารสนเทศ (Information Theory) — รุ่นแรก

ใช้ Shannon entropy จากสัดส่วนการเปลี่ยนแปลงราคากลางสามทิศทางตามข้อ 9.1 ค่าใกล้ศูนย์บอกว่าทิศทางหนึ่งเกิดบ่อยมาก ซึ่งอาจเป็นกรณีราคานิ่งตลอดช่วง เก็บจำนวนตัวอย่างและตรวจผลกระทบจากความละเอียดราคา เพราะลำดับที่ต่างกันอาจมี entropy เท่ากันเมื่อสัดส่วนเท่ากัน

### 10.4 แคลคูลัสเชิงสุ่ม (Stochastic Calculus) — ศึกษาเพิ่ม

ใช้แบบจำลองราคาลอการิทึม dXₜ = μₜdt + σₜdWₜ + dJₜ เป็นกรอบแยกแนวโน้ม ความผันผวนต่อเนื่อง และการกระโดดของราคา โดยมองราคา quote ที่สังเกตได้ว่ามีสัญญาณรบกวนเพิ่มเข้ามา

- จาก mid-price คำนวณ realized variance ด้วยผลรวมกำลังสองของ log returns ในหน้าต่างที่ปิดแล้ว เก็บระยะเวลาจริงของหน้าต่างไว้ด้วย เพราะจำนวน tick เท่ากันอาจกินเวลาต่างกัน
- ศึกษาความไวต่อความถี่การสุ่มและ spread ก่อนสร้างเป้าหมายความผันผวนให้หัว Volatility การเปลี่ยนแปลงมากครั้งเดียวอาจเกิดจากข้อมูลขาดหรือ quote ผิดพลาด จึงยังสรุปว่าเป็น jump ไม่ได้
- งาน [Chen และคณะ (2026)](https://arxiv.org/abs/2611.00965) ศึกษาการประมาณความสัมพันธ์ระหว่างราคาและความแปรปรวนภายใต้ rough volatility และ microstructure noise ใช้เป็นกรอบศึกษาความคลาดเคลื่อนของข้อมูลความถี่สูง

### 10.5 การวิเคราะห์แฟร็กทัล (Fractal Analysis) — รุ่นแรก

คำนวณเลขชี้กำลังจาก detrended fluctuation analysis บน log returns หลายขนาดหน้าต่าง ใช้เป็นค่าประมาณ Hurst เมื่อสมมติฐานของอนุกรมเหมาะสม เก็บความเสถียรของความชันเมื่อเปลี่ยนช่วงขนาดหน้าต่าง และตรวจว่าได้ผลสอดคล้องกันเพียงใดระหว่างเวลาแบบ event กับเวลาจริง ค่าเกิน 0.5 เพียงอย่างเดียวยังใช้ยืนยันทิศทางราคาไม่ได้

### 10.6 การแปลงเวฟเล็ต (Wavelet Transform) — รุ่นแรก

ใช้ Haar แบบย้อนหลังแยกพลังงานของการเปลี่ยนแปลงราคาออกเป็นสามระดับ ส่งสัดส่วนพลังงานระดับละหนึ่งค่า กำหนดตัวหารเป็นผลรวมพลังงานรายละเอียดทั้งสามระดับ หากเป็นศูนย์ให้ส่ง mask ตรวจผลใกล้ขอบหน้าต่างและหลังโหลดสถานะใหม่ หลีกเลี่ยงการใช้ข้อมูลฝั่งอนาคตในการเติมขอบ

### 10.7 เรขาคณิตรีมันน์ (Riemannian Geometry) — ศึกษาเพิ่ม

มอง covariance แต่ละช่วงเป็นจุดบนปริภูมิของเมทริกซ์สมมาตรบวกแน่นอน วัดระยะ Log-Euclidean ด้วย ‖log(A) − log(B)‖F โดยใช้ matrix logarithm สำหรับ A จากช่วงปัจจุบันและ B จากช่วงอ้างอิงก่อนหน้า

- ใช้สินทรัพย์ชุดเดียวกันในลำดับเดียวกัน ตรวจค่าเฉพาะให้เป็นบวกก่อนคำนวณ บันทึกการปรับเสถียรภาพทุกครั้ง หากชุดสินทรัพย์เปลี่ยนให้สร้างฐานอ้างอิงใหม่
- ผลลัพธ์เป็นคะแนนการเปลี่ยนโครงสร้างร่วมระดับพอร์ต ถ้าต้องการแยกผลจากขนาดความผันผวน ให้คำนวณบน correlation matrix ที่ผ่านการตรวจเงื่อนไขเดียวกัน
- [Latent Continuum of Regimes in Limit Order Book Dynamics (2026)](https://arxiv.org/abs/2610.05740) ศึกษาเรขาคณิตของ covariance บนข้อมูลสมุดคำสั่งซื้อขาย ใช้เป็นที่มาของแนวคิดคะแนนต่อเนื่อง การใช้กับ MT5 quote ticks ยังต้องตรวจสอบ

### 10.8 การวิเคราะห์ข้อมูลเชิงทอพอโลยี (Topological Data Analysis) — ศึกษาเพิ่ม

สร้างกลุ่มจุดจากเวกเตอร์ผลตอบแทนย้อนหลังหลายระยะในหน้าต่างปิดแล้ว ปรับสเกลด้วยข้อมูลอดีต ใช้ persistent homology ดูว่ากลุ่มจุดเชื่อมเข้าหากันและเกิดวงเมื่อเปลี่ยนเกณฑ์ระยะทางอย่างไร

- สรุปจำนวนกลุ่มที่ยังแยกกัน ณ เกณฑ์ที่กำหนดและอายุของวงที่คงอยู่นานที่สุด กำหนดจำนวนจุดและระยะหน่วงให้สม่ำเสมอเพื่อควบคุมผลจากความหนาแน่นของข้อมูล
- เริ่มคำนวณย้อนหลังบน CPU วัดเวลาและ RAM ก่อนพิจารณาใช้ระหว่างรับ tick ตรวจว่าได้ข้อมูลเพิ่มเติมจาก volatility และ spread มากน้อยเพียงใด
- [Rachid และคณะ (2026), Procedia Computer Science](https://doi.org/10.1016/j.procs.2026.04.173) ศึกษา persistent homology กับ EUR/USD ความถี่สูง รอบนี้ตรวจได้จากบทคัดย่อที่จัดทำดัชนีเท่านั้น

### 10.9 การขนส่งเหมาะที่สุด (Optimal Transport) — รุ่นแรก

ใช้ระยะ Wasserstein-1 ระหว่างการแจกแจงเชิงประจักษ์ของสองหน้าต่างติดกันที่ไม่ทับซ้อน คำนวณแยกสำหรับ log returns และ relative spread รวมสองค่า ใช้สเกลอ้างอิงเดียวกันเพื่อรักษาความต่างของระดับและความกระจาย ค่าเพิ่มขึ้นบ่งบอกว่าการแจกแจงเปลี่ยนไป โดยยังไม่ระบุทิศทางราคา วิธีนี้วัดทีละตัวแปร ส่วนข้อ 10.7 ศึกษาความสัมพันธ์ร่วมที่อาจเปลี่ยนแม้การแจกแจงรายตัวใกล้เดิม

### 10.10 สถิติแบบเบย์ (Bayesian Statistics) — ศึกษาเพิ่ม

เริ่มจากการตรวจความน่าเชื่อถือของหัว Direction แยกตามระยะทำนาย แบ่งช่วงความน่าจะเป็นจากชุด validation แล้วใช้เฉพาะเหตุการณ์ที่ทราบผลครบแล้ว ณ เวลาประเมิน

- สำหรับเหตุการณ์ราคาขึ้นในแต่ละช่วง ใช้ prior แบบ Beta(a,b) ถ้าเกิดขึ้น k ครั้งจาก n ตัวอย่าง ภายใต้สมมติฐาน Bernoulli อิสระที่มีโอกาสคงที่ จะได้ posterior แบบ Beta(a+k,b+n−k)
- รายงานค่าเฉลี่ยและช่วงความน่าเชื่อถือของอัตราเกิดจริงเทียบกับความน่าจะเป็นเฉลี่ยที่โมเดลให้ ตรวจความไวต่อ prior และช่วงตลาด ระวัง label ที่ทับกันและความสัมพันธ์ตามเวลาซึ่งอาจทำให้ช่วงแคบเกินจริง
- วิธีนี้ประเมินอัตราเกิดในกลุ่มคำพยากรณ์ สำหรับการประมาณ Hurst และ volatility ร่วมกันให้ศึกษา [Sagor, Boone และ Ghanam (2026)](https://arxiv.org/abs/2606.28522) ซึ่งใช้แบบจำลอง fractional และประยุกต์กับการกำหนดราคาออปชัน ข้อเสนอ Beta ข้างต้นเป็นการประยุกต์แยกสำหรับ A-nanTa

### ขอบเขตที่มีผลต่อโมเดล

ยังคงอินพุตรุ่นแรก 24 + 8 = **32 ค่าต่อแท่งต่อสาย** โดย 8 ค่าประกอบด้วย entropy 1, Hurst 1, Haar 3, Wasserstein 2 และ Mahalanobis 1 ส่วน covariance ข้ามสินทรัพย์ส่งแยกให้ระดับพอร์ต ทฤษฎีความน่าจะเป็นใช้ที่หัวทำนาย ข้อ 10.4, 10.7, 10.8 และ 10.10 เป็นหัวข้อวิจัยเพิ่มเติม ยังไม่มีผลทดลองหรือการเพิ่มภาระประมวลผลในระบบที่ใช้งานจริง
