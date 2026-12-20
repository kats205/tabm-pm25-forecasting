"""Render N16_Audit.pdf from the checked-in House reports. Requires ReportLab, Arial."""
import csv
import json
import os
from pathlib import Path
from statistics import mean
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'results/house'
FONTS = Path(os.environ.get('AUDIT_FONTS', 'C:/Windows/Fonts'))
for name, file in [('Body', 'arial.ttf'), ('Strong', 'arialbd.ttf')]:
    pdfmetrics.registerFont(TTFont(name, str(FONTS / file)))
pdfmetrics.registerFontFamily('Body', normal='Body', bold='Strong')
W,H = A4
M = 43
L = W-2*M
ink,muted,accent,light,pale = '#132F47','#435C70','#006D65','#E4F4F0','#F0F4F8'
source = 'https://proceedings.iclr.cc/paper_files/paper/2025/file/c1ba41c694834aeef91ae161711d4939-Paper-Conference.pdf'
repo = 'https://github.com/kats205/tabm-pm25-forecasting/tree/reproduce/house-16h'
original = 'https://github.com/yandex-research/tabm/tree/b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c/paper'
c = Canvas(str(ROOT/'N16_Audit.pdf'),pagesize=A4)
c.setTitle('N16 | Thẩm định và tái lập TabM trên House 16H')
c.setAuthor('Nhóm 16 – IT1.237.3')
def box(x,y,w,h,color):
    c.setFillColor(HexColor(color))
    c.rect(x,H-y-h,w,h,fill=1,stroke=0)
def text(x,y,s,size=10,font='Body',color=ink,right=False):
    c.setFillColor(HexColor(color))
    c.setFont(font,size)
    (c.drawRightString if right else c.drawString)(x,H-y,s)
def para(y,s,size=10.6,leading=15.5,x=M,w=L,color=ink):
    p = Paragraph(s, ParagraphStyle('text',fontName='Body',fontSize=size,
                  leading=leading,textColor=HexColor(color)))
    h=p.wrap(w,1000)[1]
    p.drawOn(c,x,H-y-h)
    return y+h
def title(y,s):
    text(M,y+14,s,13.5,'Strong',accent)
    return y+22
def begin(n,s,caption):
    box(M,32,L,3,accent)
    text(M,53,'IT1.237.3    /    HỌC MÁY CƠ BẢN                                      NHÓM 16',9,'Strong',accent)
    text(W-M,53,caption,9,'Strong',muted,True)
    text(M,92,s,23,'Strong')
    box(M,790,L,1,'#C6D6DD')
    text(M,808,'TabM   /   ICLR 2025      •      Thẩm định và tái lập trên House 16H',9,'Body',muted)
    text(W-M,808,f'0{n}   /   03',9,'Strong',accent,True)
def trend(y):
    curves=[]
    with (DATA/'curves.csv').open(encoding='utf-8') as f:
        curves=list(csv.DictReader(f))
    points=[(int(r['epoch']),float(r['val_rmse']),int(r['selected'])) for r in curves if int(r['seed'])==0]
    low=min(p[1] for p in points)
    high=max(p[1] for p in points)
    x=lambda t:M+54+(L-73)*(t-1)/(len(points)-1)
    h=lambda v:y+77-46*(v-low)/(high-low)
    box(M,y,L,99,pale)
    best=next(p for p in points if p[2])
    text(M+11,y+16,'RMSE validation  /  seed 0',9.5,'Strong')
    text(W-M-12,y+16,f'Chọn epoch {best[0]}   •   {len(points)} epoch',9,'Strong',accent,True)
    for val in [high,low]:
        text(M+46,h(val)+3,fmt(val,0),8,'Body',muted,True)
        box(M+53,h(val),L-69,.45,'#A0B7C0')
    c.setStrokeColor(HexColor(accent))
    c.setLineWidth(1.4)
    for a,b in zip(points,points[1:]):
        c.line(x(a[0]),H-h(a[1]),x(b[0]),H-h(b[1]))
    c.setFillColor(HexColor(ink))
    c.circle(x(best[0]),H-h(best[1]),3,fill=1,stroke=0)
    for epoch in [1,10,20,best[0],35,len(points)]:
        text(x(epoch)-3,y+91,str(epoch),8,'Body',muted)
    return y+99

def end(y):
    print('Content bottom',y)
    if y>783:
        raise ValueError('Page overflow')
    c.showPage()
def link(href,label):
    return f'<link href="{href}" color="{accent}"><u>{label}</u></link>'
def fmt(v,n=3):
    return f'{v:,.{n}f}'.translate(str.maketrans('.,',',.'))
def grid(y,cols,rows,widths):
    for j,row in enumerate([cols]+rows):
        box(M,y,L,25,ink if not j else (light if j==1 else pale))
        x=M
        for i,(s,w) in enumerate(zip(row,widths)):
            font='Strong' if j<=1 else 'Body'
            if pdfmetrics.stringWidth(s,font,9.4)>w-10:
                raise ValueError(s)
            text(x+7 if not i else x+w-7,y+16,s,9.4,font,'#FFFFFF' if not j else ink,i>0)
            x+=w
        y+=27
    return y

begin(1,'TabM học gì từ 32 nhánh?','01     THẨM ĐỊNH PAPER')
y=para(110,'<b>Gorishniy, Kotelnikov và Babenko (ICLR 2025).</b> '+link(source,'TabM: Advancing Tabular Deep Learning With Parameter-Efficient Ensembling')+'. Nhóm kiểm tra mô hình hồi quy TabM trên House 16H trước khi chuyển sang dự báo PM2.5 tại TP.HCM.')
y=title(y+14,'1   Đóng góp cốt lõi')
y=para(y,'TabM dùng chung ma trận trọng số lớn giữa nhiều mạng MLP, đồng thời cho mỗi nhánh học hệ số riêng để tạo dự báo khác nhau. Mô hình tối ưu sai số của từng nhánh khi huấn luyện và lấy trung bình các dự báo khi suy luận, nhờ đó gộp được nhiều dự báo trong một checkpoint.')
box(M,y+10,L,49,light)
text(M+14,y+29,'h[i] = ((x[i] × r[i]) W) × s[i] + b[i]',12,'Strong',accent)
text(M+14,y+47,'W dùng chung. r, s và b riêng cho nhánh i. Dấu × chỉ phép nhân theo từng phần tử.',9.6)
y=para(y+70,'<b>Bằng chứng.</b> Hình 6 (tr. 10) cho thấy trên 46 bộ dữ liệu, mức cải thiện trung bình so với MLP là 2,15% cho TabM và −0,06% khi chỉ dùng nhánh tốt nhất trên validation, TabM[B]. Bỏ bước gộp làm mất 2,21 điểm phần trăm trong so sánh này. Hình 2 (tr. 5) ghi nhận TabMmini đạt 1,96%, thấp hơn 0,19 điểm khi giảm số lớp có hệ số riêng. Đây là số tổng hợp của tác giả, không phải mức giảm RMSE riêng trên House.')
y=title(y+14,'2   Giả định khi chuyển sang dữ liệu Việt Nam')
y=para(y,'<b>Dữ liệu.</b> Bảng 1 và Bảng 4 (tr. 3, 18) phân biệt chia ngẫu nhiên với chia theo miền. House có 16 biến số và split cố định. Trong dự báo theo giờ, thời điểm đo quyết định thông tin nào thực sự có sẵn. Người vận hành cần dự báo trước một giờ, ngay cả khi cảm biến đã ngừng gửi số đo.')
y=para(y+9,'<b>Phần cứng.</b> Hình 4 (tr. 8) đo trên A100. Việc tính song song nhiều nhánh tận dụng GPU, trong khi API trên CPU có thể nhận từng yêu cầu nhỏ. Vì vậy cần đo lại độ trễ trên thiết bị đích trước khi đưa ra khuyến nghị triển khai.')
y=title(y+14,'3   Điểm nghẽn tính toán')
y=para(y,'Với k nhánh, d đầu vào và h đầu ra, lớp ở tr. 4 dùng dh + k(d + 2h) tham số thay vì k(dh + h) ở k lớp độc lập. Ví dụ d = h = 784 và k = 32 cho 689.920 so với 19.694.080 tham số ở một lớp. Bộ nhớ kích hoạt vẫn tăng theo kích thước batch × k × h. Các phép nhân ma trận tốn bậc kdh trên mỗi mẫu.')
y=para(y+8,'Bốn lớp 784 × 784 chiếm khoảng 99,5% số phép nhân tích lũy của các ma trận tuyến tính của cấu hình House. Đây là ước tính từ kích thước lớp, chưa tính hệ số riêng và chưa phải số đo độ trễ. Chọn nhánh tham lam còn phải chờ kết quả từng vòng mới xác định được tập ứng viên vòng tiếp theo.')
box(M,y+12,L,64,pale)
text(M+12,y+31,'Từ một mẫu đến một dự báo   /   House 16H',10,'Strong',accent)
text(M+12,y+49,'16 biến số     →     32 nhánh song song     →     5 khối MLP dùng chung W     →     32 giá trị',10)
text(M+12,y+65,'Huấn luyện: trung bình MSE riêng.     Suy luận: trung bình 32 giá trị cho cùng một mẫu.',9.5)
y+=80
y=para(y+12,link(source+'#page=4','Paper, tr. 4–6')+'   •   '+link(original+'/lib/deep.py','LinearEfficientEnsemble')+'   •   '+link(original+'/bin/model.py','Model.forward và loss_fn'),9.2,13,color=muted)
end(y)

begin(2,'Từ giới hạn đến phép kiểm tra','02     GIỚI HẠN VÀ GIAO THỨC')
y=title(111,'4   Giới hạn và hướng kiểm chứng')
y=para(y,'<b>Giới hạn tác giả nêu.</b> Phụ lục tr. 16 chỉ ra rằng quá trình tìm siêu tham số không ràng buộc chi phí. Cấu hình nặng hơn nhiều vẫn có thể được chọn vì một mức tăng nhỏ về chất lượng. Hình 6 cũng cho thấy TabM[G] giảm từ 2,15% xuống 2,02% về mức cải thiện trung bình trước MLP.')
y=para(y+9,'<b>M1 · Độ cũ của số đo.</b> Bảng House tr. 27 không kiểm tra mất tín hiệu liên tục theo trạm. Ở lần thăm dò HelthyAir bằng mô hình cây, thêm thời gian từ lần đo cuối vào cấu hình có cờ thiếu làm RMSE giảm từ 7,1805 xuống 6,9833 µg/m³. Chỉ 92/13.042 mẫu đánh giá thiếu PM2.5 tại giờ hiện tại. Một seed và một mốc chia chưa chứng minh hiệu quả trên TabM.')
y=para(y+8,'Nhóm sẽ học tốc độ suy giảm riêng theo trạm và cảm biến trong bước tính dự báo, lấy cảm hứng từ '+link('https://doi.org/10.1038/s41598-018-24271-9','GRU-D')+'. So với TabM có cùng cờ và độ trễ, rồi so với tốc độ học riêng theo cảm biến. Nếu không vượt đối chứng thứ hai, chưa có bằng chứng cần phân biệt trạm.')
y=para(y+9,'<b>M2 · Rủi ro khi chọn ít nhánh.</b> Mục 5.2 và D.6 dùng chất lượng dự đoán gộp trên validation. Điểm chung có thể che sai số lúc gián đoạn. Nhóm sẽ xét thêm RMSE xấu nhất khi mất tín hiệu, so với greedy cùng ngân sách 4, 8, 16 nhánh riêng biệt, rồi đo chi phí sau khi cắt thật. Chỉ chọn cấu hình bằng validation.')
y=title(y+15,'Giao thức tái lập House 16H')
y=para(y,'<b>Phạm vi.</b> Tái lập hàng TabM, hai cột Single model và Ensemble, kèm đối chứng TabM[G]. Dùng TOML đã tinh chỉnh từ 0-evaluation. Nhóm không chạy lại 100 lượt tìm siêu tham số hay toàn bộ 46 bộ dữ liệu. Dùng seed 0–14, mỗi seed huấn luyện từ đầu theo tr. 18–19.')
y=para(y+8,'<b>Đầu vào.</b> Kiểm tra SHA-256 của archive do tác giả chỉ dẫn, đối chiếu từng tệp và giữ split 14.581 train, 3.646 validation, 4.557 test. Biến đổi noisy-quantile khớp trên train, chuẩn hóa nhãn theo train rồi hoàn nguyên khi tính sai số. Không tự chia lại dữ liệu.')
y=para(y+8,'<b>Huấn luyện.</b> 5 khối MLP rộng 784, 32 nhánh, 2.848.032 tham số. Batch 256, hoán vị riêng cho từng nhánh. AdamW với tốc độ học 0,002084595 và weight decay 0,000139363 (làm tròn), dropout 0, AMP bật, chuẩn gradient giới hạn ở 1. Mất mát là MSE trên dự báo riêng của các nhánh.')
y=para(y+8,'<b>Chọn mô hình.</b> Lưu checkpoint khi RMSE validation giảm, dừng sau 16 epoch liên tiếp không cải thiện. Mã tác giả in cả test qua từng epoch nhưng chỉ dùng validation để chọn. Khi đánh giá, lấy trung bình 32 dự báo cho mỗi mẫu, sau đó tính căn của trung bình bình phương sai số trên thang nhãn gốc.')
y=para(y+13,link(original,'Mã tác giả b53fd7c')+'   •   '+link('https://huggingface.co/datasets/rototoHF/tabm-data/tree/c2d6629df1192e714e2b35ac4c6df925d938adb0','Archive House')+'   •   '+link('https://doi.org/10.17632/pk6tzrjks8.1','HelthyAir v1, CC BY 4.0')+'   •   '+link(repo+'/results/pilot','Log thăm dò của nhóm'),9.1,13,color=muted)
y=trend(y+16)
end(y)

summary=json.loads((DATA/'summary.json').read_text(encoding='utf-8'))
with (DATA/'seeds.csv').open(encoding='utf-8') as file:
    rows=list(csv.DictReader(file))
assert len(rows)==15
single=summary['single']
nrepeat=sum(int(r['greedy_picks'])>int(r['greedy_unique']) for r in rows)
begin(3,'Kết quả đối chiếu trên House','03     REPORTED VS REPRODUCED')
y=para(110,'<b>Bảng 1.</b> RMSE test theo đơn vị 10.000 như '+link(source+'#page=27','bảng house, trang 27')+'. Giá trị càng thấp càng tốt. Mỗi ô ghi trung bình ± độ lệch chuẩn mẫu. Sai lệch = |nhóm − paper| / paper × 100%.')
values=[]
for key,name in [('single','TabM · Single model'),('ensemble','TabM · Ensemble'),('greedy','TabM[G] · bổ sung')]:
    r=summary[key]
    values.append([name,str(r['n']),fmt(r['paper_mean'],4)+' ± '+fmt(r['paper_sd'],4),
                   fmt(r['mean']/10000,5)+' ± '+fmt(r['sd']/10000,5),fmt(r['delta_pct'],4)+'%'])
y=grid(y+12,['Cấu hình','n','Paper','Nhóm','Sai lệch'],values,[125,30,124,145,L-424])
y=para(y+8,'Mỗi Single model là một TabM-32. Ensemble gộp dự đoán của năm mô hình độc lập trước khi tính RMSE, theo ba nhóm seed 0–4, 5–9 và 10–14. TabM[G] dùng nguyên mã chọn nhánh của tác giả.',10,14)
y=title(y+12,'Kiểm tra ngưỡng 5% của giai đoạn tái lập')
y=para(y,f"RMSE nhóm đạt <b>{fmt(single['mean'])} ± {fmt(single['sd'])}</b> so với {fmt(single['upstream_mean'])} ± {fmt(single['upstream_sd'])} từ 15 report.json gốc. Dùng số chưa làm tròn, sai lệch là {fmt(single['delta_json_pct'],4)}%. Ví dụ trong README tác giả ghi 30.002,387 nên nhóm đối chiếu JSON từng seed với hàng đã xuất bản. Hai cột TabM đều {'đạt' if max(single['delta_pct'],summary['ensemble']['delta_pct'])<=5 else 'cần rà lại theo'} ngưỡng 5%.")
y=para(y+8,f"Nhóm tính lại RMSE từ 45 tập dự đoán đơn và 9 tập dự đoán gộp, đối chiếu TOML, epoch tốt nhất và log dừng sớm. Sai lệch lớn nhất giữa hai lần chạy cùng seed là {fmt(max(float(t['diff_pct']) for t in rows))}%. Chênh lệch giữa các thiết bị có thể đến từ số học hỗn hợp và kernel GPU. Chưa có thí nghiệm tách riêng nguyên nhân.")
y=title(y+12,'Môi trường và thời gian')
y=para(y,f"Windows, Python 3.10.22, RTX 3050 Ti Laptop 4 GB, driver 566.36. Tác giả dùng A100 80 GB, Pixi ghi Python 3.10.12. Thư viện chính khớp phiên bản, gồm PyTorch 2.0.1, CUDA 11.8, NumPy 1.26.3 và scikit-learn 1.3.1. Tổng timer mô hình {fmt(summary['model_seconds'],1)} giây. Tổng thời gian từ đầu đến cuối 15 log là {fmt(summary['logged_seconds']/3600,3)} giờ trên một GPU, không gồm tải dữ liệu hoặc dò siêu tham số.")
y=title(y+12,'Điểm cần lưu ý khi dùng TabM[G]')
y=para(y,f"Ở {nrepeat}/15 seed, danh sách có chỉ số lặp. Seed 1 chọn 15 lượt nhưng chỉ có 11 nhánh riêng. Trong bin/model.py dòng 742–776, mặt nạ chỉ đánh dấu nhánh đầu. Vòng lặp dừng khi không cải thiện, không kiểm tra riêng điều kiện vượt bản đủ nhánh nêu ở D.6. Giữ nguyên hành vi này cho đối chứng. Số lượt chọn không đại diện cho số nhánh cần tính.")
y=para(y+10,'<b>Giới hạn.</b> Kết quả chỉ xác nhận tái lập House. Hiệu quả M1, M2 trên HelthyAir và mục tiêu giảm chi phí của giai đoạn nâng cấp vẫn cần đo.',10,14)
y=para(y+10,link(repo+'/notebooks/reproduce.ipynb','Notebook')+'   •   '+link(repo+'/results/house','Bảng 15 seed và log')+'   •   '+link(repo+'/scripts/audit_house.py','Mã kiểm tra')+'   •   '+link(repo+'/docs/evidence','Minh chứng CORE A*'),9.3,13)
y=para(y+6,'Khai báo AI. Nhóm dùng OpenAI Codex để kiểm tra mã, tự động hóa chạy và đối chiếu số liệu, soạn notebook và báo cáo. Dữ liệu kết quả được trích từ các lần chạy có log.',9,12,color=muted)
end(y)
c.save()
