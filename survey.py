"""Segmented RF survey and paired envelope measurements."""
import csv, ctypes, time
import numpy as np
from device import device_args
from scipy.signal import correlate, find_peaks, resample_poly
from PyQt5 import QtCore as C, QtWidgets as W
import pyqtgraph as pg

def match(y, ref):
    # Pearson coefficient at each valid lag, with local DC removal.
    ref = ref - ref.mean()
    n = len(ref)
    def sums(x):
        s = np.r_[0., np.cumsum(x, dtype=float)]
        return s[n:] - s[:-n]
    y = np.asarray(y, float)
    y -= y.mean()
    energy = np.maximum(sums(y*y) - sums(y)**2/n, 0)
    r = abs(correlate(y, ref, mode='valid', method='fft')) / np.sqrt(
        np.maximum(energy * np.dot(ref, ref), 1e-30))
    i = int(r.argmax())
    return min(1., float(r[i])), i

def order(rows):
    return sorted(rows, key=lambda r:(r[3] is not None, r[3] if r[3] is not None else 0, r[1]), reverse=True)

class Cancelled(Exception): pass

class Survey(C.QThread):
    progress = C.pyqtSignal(int,str)
    segment = C.pyqtSignal(object,object)
    ranking = C.pyqtSignal(object)
    result = C.pyqtSignal(str)

    def __init__(self, cfg, wav):
        super().__init__()
        self.cfg, self.wav = cfg, wav
        self.rng = np.random.default_rng(16)
        self.play = ctypes.WinDLL('winmm').PlaySoundW
        self.radio = self.stream = None

    def check(self):
        if self.isInterruptionRequested(): raise Cancelled()

    def run(self):
        try:
            self.measure()
            msg = '完成'
        except Cancelled:
            msg = '已停止，保留已有结果'
        except Exception as e:
            msg = '中断 · '+str(e)
        finally:
            self.stream = self.radio = None
        self.result.emit(msg)

    def setup(self, rate):
        if self.cfg['demo']: return rate
        import uhd
        self.uhd = uhd
        if self.radio is None:
            self.radio = uhd.usrp.MultiUSRP(device_args())
            self.radio.set_rx_antenna(self.cfg['port'],0)
            self.radio.set_rx_gain(self.cfg['gain'],0)
        self.stream = None
        self.radio.set_rx_rate(rate)
        args = uhd.usrp.StreamArgs('fc32','sc16')
        args.channels = [0]
        self.stream = self.radio.get_rx_stream(args)
        return self.radio.get_rx_rate()

    def tune(self, fc):
        if self.cfg['demo']: return fc
        self.radio.set_rx_freq(self.uhd.types.TuneRequest(fc),0)
        time.sleep(.045)
        return self.radio.get_rx_freq()

    def read(self, count, trigger=None):
        u = self.uhd.types
        md = u.RXMetadata()
        buf = np.empty((1,count), np.complex64)
        burst = self.radio.get_rx_rate()>10e6
        if burst and count>65536:
            return np.concatenate([self.read(min(65536,count-start)) for start in range(0,count,65536)])
        cmd = u.StreamCMD(u.StreamMode.num_done if burst else u.StreamMode.start_cont)
        if burst: cmd.num_samps=count
        cmd.stream_now = True
        self.stream.issue_stream_cmd(cmd)
        pos = 0
        played = False
        try:
            while pos<count:
                self.check()
                got = self.stream.recv(buf[:,pos:pos+32768],md,1.)
                if md.error_code != u.RXMetadataErrorCode.none or not got:
                    raise RuntimeError('采集不连续，降低扫频采样率后重试 '+md.strerror())
                pos += got
                if trigger is not None and not played and pos>=100000:
                    self.check()
                    if not self.play(trigger,None,7): raise RuntimeError('音频输出失败')
                    played = True
        finally:
            if played: self.play(None,None,0)
            if not burst: self.stream.issue_stream_cmd(u.StreamCMD(u.StreamMode.stop_cont))
            # Drain residual packets before the next retune.
            for _ in range(0 if burst else 100):
                if not self.stream.recv(buf[:,:32768],md,.02): break
        return buf[0]

    def measure(self):
        c = self.cfg
        lo,hi,n = c['lo'],c['hi'],c['fft']
        self.progress.emit(0,'初始化接收机…')
        fs = self.setup(c['rate'])
        width = .35*fs
        count = int(np.ceil((hi-lo)/width))
        win = np.hanning(n)
        win /= win.sum()
        offsets = np.fft.fftshift(np.fft.fftfreq(n,1/fs))
        rows = []
        limit = 50 if c['active'] else 100
        pieces = np.linspace(lo,hi,count+1)
        self.target = lo+.61*(hi-lo)
        for j,(left,right) in enumerate(zip(pieces,pieces[1:])):
            self.check()
            self.progress.emit(int(limit*j/count),f'静音扫频 {j+1}/{count}    {left/1e6:.4f} – {right/1e6:.4f} MHz')
            # Keep each tile on one side of DC whenever tuning limits permit.
            mid = (left+right)/2
            center = mid-.22*fs if mid-.22*fs>=70e6 else mid+.22*fs
            fc = self.tune(center)
            x = fc+offsets
            if c['demo']:
                p = self.rng.gamma(8,1e-11/8,n)
                for frac,db in [(.18,-40),(.61,-62),(.82,-50)]:
                    f = lo+frac*(hi-lo)
                    p += 10**(db/10)*np.exp(-.5*((x-f)/(fs/n))**2)
                time.sleep(.03)
            else:
                block = self.read(n*(c['frames']+1))[n:].reshape(-1,n)
                p = np.fft.fftshift(np.mean(abs(np.fft.fft(block*win))**2,axis=0))
            ok = (x>=left)&(x<right)
            y = 10*np.log10(p+1e-20)
            floor = np.median(y[ok])
            ids = find_peaks(y,height=floor+c['threshold'],distance=max(4,int(.025*n*1e6/fs)))[0]
            ids = ids[ok[ids]]
            rows.extend([x[i],y[i]-floor,y[i],None,None,None,None] for i in ids[np.argsort(-y[ids])[:c['top']]])
            rows = order(rows)[:4*c['top']]
            idx = np.flatnonzero(ok)
            step = max(1,int(np.ceil(len(idx)/max(32,120000/count))))
            idx = np.array([a[np.argmax(y[a])] for a in np.array_split(idx,int(np.ceil(len(idx)/step)))])
            self.segment.emit(x[idx]/1e6,y[idx])
        chosen = []
        for r in order(rows):
            if all(abs(r[0]-q[0])>=25000 for q in chosen): chosen.append(r)
            if len(chosen)>=c['top']: break
        self.ranking.emit([r[:] for r in chosen])
        if not chosen:
            self.progress.emit(100,'无超过门限的峰，请降低门限')
            return
        if c['active']:
            self.check()
            if abs(self.setup(1e6)-1e6)>1: raise RuntimeError('复测需要 1 MS/s')
            ref = resample_poly(np.frombuffer(self.wav,dtype='<i2',offset=44).astype(float)/32768,125,96)
            audio = ctypes.create_string_buffer(self.wav)
            for j,r in enumerate(chosen):
                self.check()
                f = r[0]
                fc = self.tune(f-125000 if f>=70.125e6 else f+125000)
                scores = []
                for on in (False, True):
                    self.check()
                    stage = '播放 Chirp' if on else '静音对照'
                    self.progress.emit(50+int(25*(2*j+int(on))/len(chosen)),f'复测 {j+1}/{len(chosen)}    {f/1e6:.6f} MHz    {stage}')
                    size = len(ref)+37500
                    if c['demo']:
                        env = 1+self.rng.normal(0,.03,size)
                        if on and abs(f-self.target)<fs/n:
                            env[10000:10000+len(ref)] += .06*ref/max(abs(ref))
                    else:
                        iq = self.read(16*size,audio if on else None)
                        for a in range(0,len(iq),100000):
                            self.check()
                            part = iq[a:a+100000]
                            part *= np.exp(-2j*np.pi*((f-fc)/1e6)*np.arange(a,a+len(part)))
                        env = abs(resample_poly(iq,1,16))
                    # Exclude filter end transients, allow audio buffering and propagation.
                    score,k = match(env[2500:-2500],ref)
                    scores.append(score)
                r[3:] = [scores[1]-scores[0],*scores,(k+2500)/62.5]
                self.ranking.emit([v[:] for v in order(chosen)])
        self.progress.emit(100,f'已筛选 {len(chosen)} 个候选点')

class SurveyDialog(W.QDialog):
    def __init__(self,parent,tone):
        super().__init__(parent)
        self.host,self.tone = parent,tone
        self.worker = None
        self.rows = []
        self.setWindowTitle('宽带扫频与 Chirp 复测')
        self.resize(1060,720)
        box = W.QVBoxLayout(self)
        def row(*items):
            h = W.QHBoxLayout()
            for a in items: h.addWidget(W.QLabel(a) if isinstance(a,str) else a)
            box.addLayout(h)
        def number(lo,hi,v,dec=0):
            w = W.QDoubleSpinBox() if dec else W.QSpinBox()
            if dec: w.setDecimals(dec)
            w.setRange(lo,hi)
            w.setValue(v)
            return w
        self.lo = number(70,6000,95,6)
        self.hi = number(70,6000,105,6)
        self.top = number(1,100,6)
        self.threshold = number(3,80,10)
        self.frames = number(2,64,8)
        self.active = W.QCheckBox('逐点同步复测（实机将播放声音）')
        self.go,self.stop,self.export,self.jump = [W.QPushButton(t) for t in ('开始扫频','停止','导出排名 CSV','回到选中频点')]
        self.go.setStyleSheet('background:#42e4cc;color:#092630;font-weight:bold')
        self.summary = W.QLabel()
        self.summary.setWordWrap(True)
        box.addWidget(self.summary)
        row('起始 MHz',self.lo,'结束 MHz',self.hi,'平均帧',self.frames,'门限 dB',self.threshold,'复测上限',self.top)
        row(self.active,self.go,self.stop,self.export,self.jump)
        self.status = W.QLabel('静音扫频按峰值高出本段背景的幅度排序。同步复测按相关增量排序。')
        self.status.setWordWrap(True)
        box.addWidget(self.status)
        self.bar = W.QProgressBar()
        box.addWidget(self.bar)
        self.plot = pg.PlotWidget()
        self.plot.setLabel('left','dBFS')
        self.plot.setLabel('bottom','MHz')
        self.plot.showGrid(x=True,y=True,alpha=.25)
        self.line = self.plot.plot(pen='#42e4cc')
        self.points = self.plot.plot(pen=None,symbol='o',symbolBrush='#ffbd62')
        box.addWidget(self.plot,1)
        self.table = W.QTableWidget(0,7)
        self.table.setHorizontalHeaderLabels(['频率 MHz','高出背景 dB','峰值 dBFS','相关增量 ↓','静音 |r|','刺激 |r|','对齐位置 ms'])
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        box.addWidget(self.table,1)
        box.addWidget(W.QLabel('相关增量 = 刺激 |r| − 静音 |r|。对齐位置从采集起点计。双击候选点可回到实时接收。'))
        self.go.clicked.connect(self.begin)
        self.stop.clicked.connect(self.cancel)
        self.jump.clicked.connect(self.retune)
        self.table.cellDoubleClicked.connect(self.retune)
        self.export.clicked.connect(self.save)
        self.controls(False)
        self.timer = C.QTimer(self)
        self.timer.timeout.connect(self.redraw)

    def showEvent(self,event):
        h = self.host
        self.summary.setText(f'{h.src.currentText()}   {h.port.currentText()}   {h.fs.currentText()} MS/s   FFT {h.n.currentText()}   增益 {h.g.value()} dB    |    Chirp {h.a.value()} → {h.b.value()} Hz，{h.t.value()} 秒，幅度 {h.level.value()}%    ·    参数取自主窗口，模拟模式无声')
        super().showEvent(event)

    def controls(self,busy):
        for w in [self.go,self.lo,self.hi,self.top,self.threshold,self.frames,self.active]:
            w.setEnabled(not busy)
        self.stop.setEnabled(busy)
        self.export.setEnabled(not busy and bool(self.rows))
        self.jump.setEnabled(self.export.isEnabled())

    def begin(self):
        h = self.host
        lo,hi = self.lo.value()*1e6,self.hi.value()*1e6
        if hi-lo<50000: return self.status.setText('结束频率需比起始频率高至少 0.05 MHz')
        if self.active.isChecked() and (h.t.value()>10 or h.a.value()==h.b.value()):
            return self.status.setText('请在主窗口设置不超过 10 秒且起止频率不同的 Chirp')
        self.cfg = dict(lo=lo,hi=hi,rate=float(h.fs.currentText())*1e6,fft=int(h.n.currentText()),
            gain=h.g.value(),port=h.port.currentText(),demo=bool(h.src.currentIndex()),top=self.top.value(),
            threshold=self.threshold.value(),frames=self.frames.value(),active=self.active.isChecked(),
            start_Hz=h.a.value(),end_Hz=h.b.value(),duration_s=h.t.value(),level_pct=h.level.value())
        self.rank([])
        self.line.clear()
        self.x,self.y = [],[]
        self.plot.setXRange(lo/1e6,hi/1e6,padding=.01)
        self.plot.enableAutoRange(axis='y')
        self.controls(True)
        self.bar.setValue(0)
        self.worker = Survey(self.cfg,self.tone(h.a.value(),h.b.value(),h.t.value(),h.level.value()))
        self.worker.progress.connect(self.update_status)
        self.worker.segment.connect(self.append)
        self.worker.ranking.connect(self.rank)
        self.worker.result.connect(self.report)
        self.worker.finished.connect(self.finish)
        self.timer.start(350)
        self.worker.start()

    def append(self,x,y):
        self.x.append(x)
        self.y.append(y)

    def redraw(self):
        if self.x: self.line.setData(np.concatenate(self.x),np.concatenate(self.y))

    def update_status(self,n,s):
        self.bar.setValue(n)
        self.status.setText(s)

    def report(self,s):
        label = '模拟' if self.cfg['demo'] else 'B200'
        self.status.setText(label+'  ·  '+s+'  ·  '+self.status.text())

    def finish(self):
        self.timer.stop()
        self.redraw()
        self.controls(False)

    def rank(self,rows):
        self.rows = rows
        self.table.setRowCount(len(rows))
        self.points.setData([r[0]/1e6 for r in rows],[r[2] for r in rows])
        for j,r in enumerate(rows):
            for i,v in enumerate(r):
                value = '—' if v is None else (f'{v/1e6:.6f}' if i==0 else f'{v:.4f}' if 3<=i<=5 else f'{v:.2f}')
                self.table.setItem(j,i,W.QTableWidgetItem(value))
        if rows:self.table.selectRow(0)

    def cancel(self):
        if self.worker: self.worker.requestInterruption()

    def reject(self):
        if self.worker and self.worker.isRunning():
            self.cancel()
            return
        super().reject()

    def retune(self,*_):
        if not self.jump.isEnabled() or self.table.currentRow()<0:return
        h = self.host
        f = self.rows[self.table.currentRow()][0]
        h.src.setCurrentIndex(int(self.cfg['demo']))
        h.port.setCurrentText(self.cfg['port'])
        h.g.setValue(self.cfg['gain'])
        h.fs.setCurrentText(format(self.cfg['rate']/1e6,'g'))
        h.n.setCurrentText(str(self.cfg['fft']))
        h.fc.setValue((f-125000 if f>=70.125e6 else f+125000)/1e6)
        h.focus_hz = f
        self.accept()
        h.launch()

    def save(self):
        name,_ = W.QFileDialog.getSaveFileName(self,'导出排名','survey.csv','CSV (*.csv)')
        if not name:return
        try:
            with open(name,'w',newline='',encoding='utf-8-sig') as out:
                w = csv.writer(out)
                w.writerow(['rank','Hz','above_median_dB','peak_dBFS','delta_r','quiet_abs_r','active_abs_r','alignment_ms',*self.cfg])
                for j,r in enumerate(self.rows,1): w.writerow([j,*r,*self.cfg.values()])
        except OSError as e: W.QMessageBox.warning(self,'CSV',str(e))
