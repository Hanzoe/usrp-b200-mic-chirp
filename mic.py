import sys, time, io, wave, ctypes, csv
from collections import deque
import numpy as np
from device import device_args
from scipy.signal import find_peaks
from PyQt5 import QtCore as C, QtWidgets as W
import pyqtgraph as pg

pg.setConfigOptions(background='#0c1624', foreground='#b7cada')
TEAL, GOLD, BLUE = '#42e4cc','#ffbd62','#8eacff'

def tone(a,b,t,level):
    x=np.arange(round(48000*t))/48000
    y=np.sin(2*np.pi*(a*x+(b-a)*x*x/(2*t)))
    y*=np.minimum(1,np.minimum(x,t-x)/.02)
    data=io.BytesIO()
    with wave.open(data,'wb') as w:
        w.setparams((1,2,48000,0,'NONE',''))
        w.writeframes((32767*y*level/100).astype('<i2').tobytes())
    return data.getvalue()

class Receiver(C.QThread):
    info=C.pyqtSignal(str)
    def __init__(self,config):
        super().__init__()
        self.cfg=self.requested=config
        self.target=round(config[0])
        self.latest=None
        self.stop=False
        self.avg=8
        self.reset=False
    def run(self):
        try:
            radio=None
            while not self.stop:
                self.cfg=self.requested
                if self.cfg[-1]:
                    radio=None
                elif radio is None:
                    import uhd
                    radio=uhd.usrp.MultiUSRP(device_args())
                self.collect(radio)
        except Exception as e:
            self.info.emit('接收失败  '+str(e))
    def collect(self,radio):
        fc,fs,gain,port,n,demo=self.cfg
        fc=tuned=self.target
        burst=fs>10e6
        stream=None
        if not demo:
            import uhd
            if abs(radio.get_rx_rate()-fs)>1:radio.set_rx_rate(fs)
            radio.set_rx_freq(uhd.types.TuneRequest(float(fc)),0)
            radio.set_rx_gain(gain,0)
            radio.set_rx_antenna(port,0)
            fs,fc=radio.get_rx_rate(),radio.get_rx_freq()
            args=uhd.usrp.StreamArgs('fc32','sc16')
            args.channels=[0]
            stream=radio.get_rx_stream(args)
            md=uhd.types.RXMetadata()
            mode=uhd.types.StreamMode
            cmd=uhd.types.StreamCMD(mode.num_done if burst else mode.start_cont)
            if burst:cmd.num_samps=n
            cmd.stream_now=True
            if not burst:stream.issue_stream_cmd(cmd)
        batch=n if demo or burst else max(n,65536 if fs>=10e6 else 16384)
        buf=np.empty((1,batch),np.complex64)
        win=np.hanning(n)
        win/=win.sum()
        k=np.arange(n)
        freq=fc+np.fft.fftshift(np.fft.fftfreq(n,1/fs))
        stamp=0
        drops=pos=0
        mean=hold=None
        try:
            while not self.stop and self.cfg is self.requested:
                if tuned!=self.target:
                    if stream is not None and not burst:
                        stream.issue_stream_cmd(uhd.types.StreamCMD(mode.stop_cont))
                        for _ in range(128):
                            if not stream.recv(buf,md,.01): break
                    tuned=self.target
                    fc=tuned
                    if stream is not None:
                        radio.set_rx_freq(uhd.types.TuneRequest(float(tuned)),0)
                        time.sleep(.035)
                        fc=radio.get_rx_freq()
                        if not burst:stream.issue_stream_cmd(cmd)
                    freq=fc+np.fft.fftshift(np.fft.fftfreq(n,1/fs))
                    mean=hold=None
                    stamp=pos=0
                if demo:
                    time.sleep(.035)
                    buf[0]=.001*(np.random.randn(n)+1j*np.random.randn(n))
                    for mhz,amp in [(99.62,.006),(100.24,.012),(100.48,.003*np.exp(np.sin(time.monotonic()*3))),(95.4,.012),(107.9,.01)]:
                        offset=(mhz*1e6-fc)/fs
                        if abs(offset)<.5:buf[0]+=amp*np.exp(2j*np.pi*offset*k)
                else:
                    if burst and not pos:
                        time.sleep(max(0,stamp+.036-time.monotonic()))
                        if self.stop or tuned!=self.target:continue
                        stream.issue_stream_cmd(cmd)
                    got=stream.recv(buf[:,pos:],md,.6)
                    if md.error_code==uhd.types.RXMetadataErrorCode.overflow:
                        drops+=1
                        pos=0
                        continue
                    if md.error_code!=uhd.types.RXMetadataErrorCode.none:
                        raise RuntimeError(md.strerror())
                    pos+=got
                    if pos<batch: continue
                    pos=0
                now=time.monotonic()
                if now-stamp<.03: continue
                stamp=now
                power=abs(np.fft.fftshift(np.fft.fft(buf[0,-n:]*win)))**2
                if mean is None or self.reset:
                    mean=hold=power
                    self.reset=False
                else:
                    mean=mean+(power-mean)/self.avg
                    hold=np.maximum(hold,power)
                self.latest=(now,freq,10*np.log10(mean+1e-16),10*np.log10(hold+1e-16),drops,abs(buf[0,-n:]).max(),self.cfg,tuned)
        finally:
            if stream is not None and not burst:
                stream.issue_stream_cmd(uhd.types.StreamCMD(mode.stop_cont))

class Digit(W.QLabel):
    def __init__(self,host,place):
        super().__init__('0')
        self.host,self.place=host,place
        self.setAlignment(C.Qt.AlignCenter)
        self.setFixedSize(23,46)
        self.setCursor(C.Qt.PointingHandCursor)
        self.setToolTip(f'{place:,} Hz · 滚轮或点击上半部增加、下半部减少')
        self.setStyleSheet("QLabel{font:bold 36px Consolas;color:#edf7ff;background:#09111d;border-radius:3px} QLabel:hover{background:#17668a;color:white}")
    def move_digit(self,n):
        self.host.tune(self.host.fc.value()*1e6+n*self.place)
    def wheelEvent(self,e):
        self.move_digit(e.angleDelta().y()/120)
        e.accept()
    def mousePressEvent(self,e):
        if e.button()==C.Qt.LeftButton:self.move_digit(1 if e.y()<self.height()/2 else -1)

class Panel(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('MIC  /  B200 电磁泄漏观察台')
        self.resize(1280, min(880, W.QApplication.primaryScreen().availableGeometry().height()-60))
        self.setStyleSheet("""
        QWidget{background:#101e2e;color:#dae6f3;font:14px 'Microsoft YaHei UI'}
        QPushButton,QComboBox,QSpinBox,QDoubleSpinBox{background:#20364c;border:1px solid #34516b;border-radius:4px;padding:4px}
        QPushButton:hover{background:#305372} QPushButton:disabled{color:#708398}
        QTableWidget{background:#0c1624;border:none} QHeaderView::section{background:#20364c;padding:4px;border:none}
        """)
        root=W.QVBoxLayout(self)
        header=W.QHBoxLayout()
        root.addLayout(header)
        layout=W.QHBoxLayout()
        root.addLayout(layout,1)
        side=W.QVBoxLayout()
        strip=W.QWidget()
        strip.setLayout(side)
        side.setContentsMargins(0,0,0,0)
        strip.setFixedWidth(270)
        layout.addWidget(strip)
        right=W.QVBoxLayout()
        layout.addLayout(right,1)
        right.setSpacing(3)
        def heading(txt):
            lab=W.QLabel(txt)
            lab.setStyleSheet('font:bold 16px "Microsoft YaHei UI";color:#42e4cc;padding-top:4px')
            side.addWidget(lab)
        def spin(lo,hi,val,d=0):
            x=W.QDoubleSpinBox() if d else W.QSpinBox()
            if d: x.setDecimals(d)
            x.setRange(lo,hi)
            x.setValue(val)
            x.setKeyboardTracking(False)
            return x
        def combo(items):
            x=W.QComboBox()
            x.addItems(items.split())
            return x
        def button(txt,fn):
            x=W.QPushButton(txt)
            x.clicked.connect(fn)
            return x
        def row(*items):
            box=W.QHBoxLayout()
            for x in items: box.addWidget(W.QLabel(x) if isinstance(x,str) else x)
            side.addLayout(box)
        heading('01    接收设置')
        self.src=combo('B200 模拟信号')
        self.port=combo('RX2 TX/RX')
        row(self.src,self.port)
        self.fc=spin(70,6000,100,6)
        self.fs=combo('1 2 4 8 10 16 20 25 30.72 40 50 56 61.44')
        self.fs.setCurrentText('20')
        self.n=combo('2048 4096 8192 16384 32768 65536')
        self.n.setCurrentText('16384')
        self.g=spin(0,76,30)
        self.digits=[]
        dial=W.QHBoxLayout()
        dial.setSpacing(2)
        for i in range(9,-1,-1):
            digit=Digit(self,10**i)
            self.digits.append(digit)
            dial.addWidget(digit)
            if i in (9,6,3):
                sep=W.QLabel('.')
                sep.setStyleSheet("color:#5abddb;font:bold 28px Consolas")
                dial.addWidget(sep)
        self.fc.valueChanged.connect(self.show_digits)
        self.show_digits(self.fc.value())
        row('中心 MHz',self.fc)
        row('MS/s',self.fs,'增益 dB',self.g)
        self.avg=spin(1,200,8)
        row('FFT',self.n,'平均',self.avg)
        self.start=button('▶  开始接收',self.launch)
        self.start.setStyleSheet('background:#42e4cc;color:#092630;font-weight:bold')
        self.stop=button('停止',self.halt)
        self.start.setToolTip('接收期间修改参数会自动生效')
        self.stop.setText('■  停止')
        header.addWidget(self.start)
        header.addWidget(self.stop)
        header.addSpacing(18)
        header.addLayout(dial)
        header.addWidget(W.QLabel('Hz'))
        header.addSpacing(16)
        heading('02    频谱分析')
        self.maxbox=W.QCheckBox('峰值保持')
        self.diff=W.QCheckBox('减去基线')
        row(self.maxbox,self.diff,button('重置',self.clear))
        row(button('记录当前基线',self.capture),button('导出 CSV',self.save))
        self.prom=spin(1,80,10)
        row('峰突出度 dB',self.prom,button('全频段',self.home))
        self.table=W.QTableView()
        self.table.verticalHeader().hide()
        self.table.setEditTriggers(W.QAbstractItemView.NoEditTriggers)
        self.table.setMinimumHeight(100)
        side.addWidget(self.table,1)
        from spacing import PeakSpacing
        self.spacing=PeakSpacing(self,side)
        heading('03    扬声器 Chirp')
        self.a,self.b=spin(20,20000,300),spin(20,20000,8000)
        self.t,self.level=spin(.1,60,3,1),spin(1,50,5)
        row('Hz',self.a,'→',self.b)
        row('秒',self.t,'幅度 %',self.level)
        self.loop=W.QCheckBox('循环')
        self.play=button('播放',self.sound)
        row(self.loop,self.play,button('停止声音',self.silence))
        self.status=W.QLabel('就绪    /    RX2 接收    ·    声音关闭')
        self.status.setWordWrap(True)
        from survey import SurveyDialog
        self.focus_hz=None
        self.survey=SurveyDialog(self,tone)
        self.scan=button('宽带扫频  /  Chirp 复测',self.open_scan)
        header.addStretch()
        header.addWidget(self.scan)
        root.addWidget(self.status)
        self.status.setStyleSheet('color:#98b3ce;font:14px Consolas')
        self.fs.setToolTip('≤10 MS/s 连续接收；更高采样率分帧浏览，帧间有空档。更改后自动应用。')
        self.drag=None
        self.span=None
        self.step=combo('1k 10k 100k 500k 1M 5M 10M 50M 半带宽')
        self.step.setCurrentText('100k')
        nav=W.QHBoxLayout()
        self.step.setToolTip("Shift + 滚轮调谐步长")
        nav.addWidget(button('◀ 降频',lambda:self.shift_band(-1)))
        nav.addWidget(button('升频 ▶',lambda:self.shift_band(1)))
        nav.addWidget(button('选点居中',self.center_marker))
        self.zoom_stack=deque(maxlen=30)
        self.boxmode=W.QPushButton('框选放大')
        self.boxmode.setCheckable(True)
        self.boxmode.setToolTip('打开后左键框选，或直接 Ctrl + 左键拖动。Esc 退出')
        self.boxmode.setStyleSheet('QPushButton:checked{background:#42e4cc;color:#092630}')
        self.backzoom=button('退回',self.undo_box)
        self.backzoom.setEnabled(False)
        nav.addWidget(self.boxmode)
        nav.addWidget(self.backzoom)
        self.preview=W.QLabel('Ctrl + 左拖框选  ·  左拖调谐  ·  双击居中')
        self.preview.setMinimumWidth(1)
        self.preview.setStyleSheet('color:#42e4cc')
        nav.addWidget(self.preview,1)
        header.insertWidget(header.count()-2,W.QLabel("步长"))
        header.insertWidget(header.count()-2,self.step)
        nav.setContentsMargins(0,0,0,0)
        right.addLayout(nav)
        self.apply_timer=C.QTimer(self)
        self.apply_timer.setSingleShot(True)
        self.apply_timer.timeout.connect(self.apply_settings)
        for field in (self.src,self.port,self.fs,self.n):
            field.currentIndexChanged.connect(self.schedule_settings)
        self.g.valueChanged.connect(self.schedule_settings)
        self.fc.valueChanged.connect(self.schedule_settings)
        self.fc.editingFinished.connect(lambda:self.tune(self.fc.value()*1e6))
        self.fc.setSingleStep(.1)
        self.default_hint=self.preview.text()
        def graph(title,weight):
            p=pg.PlotWidget()
            p.showGrid(x=True,y=True,alpha=.22)
            p.setMenuEnabled(False)
            font=self.font()
            font.setPixelSize(13)
            for axis in ('bottom','left'):
                p.getAxis(axis).setTickFont(font)
            if weight!=2:
                p.getAxis('bottom').tickStrings=lambda values,scale,spacing:[f'{v:.{min(6,max(2,int(np.ceil(-np.log10(spacing)))+1))}f}' for v in values] if spacing>0 else []
            right.addWidget(p,weight)
            return p
        self.p=graph('',6)
        self.p.getAxis('bottom').setHeight(28)
        self.p.getAxis('left').setWidth(73)
        self.p.setMouseEnabled(x=False,y=False)
        self.p.addLegend(offset=(8,4),colCount=3,labelTextSize='10pt')
        self.line=self.p.plot(pen='#80ddff',name='平均',fillLevel=-160,brush=pg.mkBrush(23,106,181,105))
        self.high=self.p.plot(pen=GOLD,name='保持')
        self.ref=self.p.plot(pen=BLUE,name='基线')
        self.dots=self.p.plot(pen=None,symbol='o',symbolSize=7,symbolBrush=GOLD)
        self.mark=pg.InfiniteLine(angle=90,pen=pg.mkPen('w',style=C.Qt.DashLine))
        self.p.addItem(self.mark,ignoreBounds=True)
        self.label=W.QLabel('点击曲线或左侧峰值表选点')
        self.label.setStyleSheet('color:#ffbd62;font:bold 16px Consolas')
        self.label.setMinimumWidth(1)
        self.water=graph('',5)
        self.water.setXLink(self.p)
        self.water.getAxis('left').setWidth(73)
        self.water.getAxis('left').setStyle(showValues=False,tickLength=0)
        self.water.setLabel('left','瀑布 · MHz')
        self.water.hideAxis('bottom')
        self.wmark=pg.InfiniteLine(angle=90,pen=pg.mkPen('#ffbf58',width=1))
        self.water.addItem(self.wmark,ignoreBounds=True)
        self.boxes=[]
        for chart in (self.p,self.water):
            box=pg.LinearRegionItem(movable=False,brush=pg.mkBrush(66,228,204,55),pen=pg.mkPen(TEAL,width=2))
            box.setZValue(50)
            chart.addItem(box,ignoreBounds=True)
            box.hide()
            self.boxes.append(box)
        self.cursors=[]
        for chart in (self.p,self.water):
            cross=pg.InfiniteLine(angle=90,pen=pg.mkPen('#80cdeb',style=C.Qt.DotLine))
            chart.addItem(cross,ignoreBounds=True)
            cross.hide()
            self.cursors.append(cross)
        self.water.setMouseEnabled(False,False)
        self.img=pg.ImageItem(axisOrder='row-major')
        self.img.setLookupTable(pg.ColorMap([0,.26,.5,.68,.84,1],['#04091b','#102762','#135cc1','#04d0ef','#ffd65c','#ff4735']).getLookupTable())
        self.water.addItem(self.img)
        bottom=W.QHBoxLayout()
        bottom.addWidget(self.label,1)
        self.track=W.QCheckBox('30 秒趋势')
        self.floor=spin(-160,-30,-115)
        self.range_db=spin(10,120,55)
        self.floor.setFixedWidth(78)
        self.range_db.setFixedWidth(67)
        for widget in [self.track,W.QLabel('底色 dB'),self.floor,W.QLabel('范围'),self.range_db]:
            bottom.addWidget(widget)
        right.addLayout(bottom)
        self.hist=graph('',2)
        self.hist.hide()
        self.track.toggled.connect(self.hist.setVisible)
        self.hist.setXRange(-30,0,padding=0)
        self.hist.setLabel('left','dBFS')
        self.trace=self.hist.plot(pen=GOLD)
        self.views={self.p.viewport():self.p,self.water.viewport():self.water}
        for viewport,plot in self.views.items():
            viewport.installEventFilter(self)
            plot.scene().sigMouseClicked.connect(lambda e,p=plot:self.click(e,p))
        self.rx=self.frame=self.base=self.error=None
        self.history=deque()
        self.diff.setEnabled(False)
        self.timer=C.QTimer(self)
        self.timer.timeout.connect(self.refresh)
        self.timer.start(50)
        self.audio=None
        self.player=ctypes.WinDLL("winmm").PlaySoundW
        self.spacing.attach(self.p)
        self.diff.toggled.connect(self.spacing.reset)
        self.diff.toggled.connect(self.home)
        self.prom.valueChanged.connect(self.spacing.reset)
        self.maxbox.toggled.connect(self.render)
        for field in (self.g,self.fc,self.avg,self.prom,self.floor,self.range_db):
            commit=C.QTimer(field)
            commit.setSingleShot(True)
            commit.timeout.connect(field.interpretText)
            field.lineEdit().textEdited.connect(lambda _,t=commit:t.start(450))
        self.prom.valueChanged.connect(self.render)
        for field in (self.floor,self.range_db):
            field.valueChanged.connect(self.update_palette)
    def update_palette(self,*_):
        self.img.setLevels((self.floor.value(),self.floor.value()+self.range_db.value()))
    def show_digits(self,mhz):
        for digit,v in zip(self.digits,f'{round(mhz*1e6):010d}'):
            digit.setText(v)
    def settings(self):
        return (self.fc.value()*1e6,float(self.fs.currentText())*1e6,self.g.value(),
                self.port.currentText(),int(self.n.currentText()),self.src.currentIndex())
    def schedule_settings(self,*_):
        if self.rx and self.rx.isRunning() and not self.rx.stop:
            self.apply_timer.start(240)
    def apply_settings(self):
        if not self.rx or self.rx.stop or not self.rx.isRunning():return
        if self.drag:
            self.apply_timer.start(120)
            return
        cfg=self.settings()
        if self.rx.target!=round(cfg[0]):self.tune(cfg[0])
        if cfg[1:]!=self.rx.requested[1:]:
            self.status.setText('正在应用接收参数…')
            self.rx.requested=cfg
    def tune(self,hz):
        hz=max(70000000,min(6000000000,round(hz)))
        self.fc.setValue(hz/1e6)
        if self.rx and self.rx.isRunning() and not self.rx.stop:
            if self.rx.target!=hz:
                self.rx.target=hz
                self.status.setText(f'正在调谐至 {hz/1e6:.6f} MHz …')
        else:
            self.status.setText('已设置中心频率，点击开始接收')
    def shift_band(self,direction):
        step=self.step.currentText()
        if step=='半带宽':
            size=(self.rx.cfg[1] if self.rx and self.rx.isRunning() else float(self.fs.currentText())*1e6)/2
        else:
            size=int(step[:-1])*(1000 if step[-1]=='k' else 1000000)
        self.tune(self.fc.value()*1e6+direction*size)
    def center_marker(self):
        if self.frame:self.tune(self.frame[1][self.i])
    def undo_box(self):
        if self.zoom_stack:
            self.p.setXRange(*self.zoom_stack.pop(),padding=0)
            self.backzoom.setEnabled(bool(self.zoom_stack))
    def keyPressEvent(self,event):
        if event.key()==C.Qt.Key_Escape:
            self.boxmode.setChecked(False)
            if self.drag and self.drag.get('box'):
                self.drag=None
                for viewport in self.views:viewport.unsetCursor()
                for box in self.boxes:box.hide()
                self.preview.setText(self.default_hint)
            return
        super().keyPressEvent(event)
    def eventFilter(self,obj,event):
        kind=event.type()
        if kind==C.QEvent.Leave and self.drag is None:
            for line in self.cursors:line.hide()
            self.preview.setText(self.default_hint)
        if kind not in (C.QEvent.Wheel,C.QEvent.MouseButtonPress,C.QEvent.MouseButtonRelease,
                        C.QEvent.MouseButtonDblClick,C.QEvent.MouseMove):
            return False
        plot=self.views.get(obj)
        if plot is None:return False
        if self.drag is not None and kind in (C.QEvent.MouseMove,C.QEvent.MouseButtonRelease):
            d=self.drag
            end=kind==C.QEvent.MouseButtonRelease
            if end and event.button()!=d['button']:return True
            dx=d['start']-event.pos().x()
            if end:
                self.drag=None
                obj.unsetCursor()
                self.preview.setText(self.default_hint)
            if d.get('box'):
                lo,hi=d['bounds']
                a,b=sorted((d['anchor'],d['anchor']-dx*d['scale']))
                f=self.frame[1]
                a=max(lo,a,f[0]/1e6)
                b=min(hi,b,f[-1]/1e6)
                valid=abs(dx)>=5 and b-a>=4*(f[1]-f[0])/1e6
                for box in self.boxes:
                    box.setVisible(valid and not end)
                    if valid and not end:box.setRegion((a,b))
                if valid and end:
                    self.zoom_stack.append((lo,hi))
                    self.backzoom.setEnabled(True)
                    self.p.setXRange(a,b,padding=0)
                elif valid:
                    self.preview.setText(f'{a:.6f} – {b:.6f} MHz   {(b-a)*1000:.2f} kHz')
                return True
            if not d['moved'] and abs(dx)<5:
                if end and d['button']==C.Qt.LeftButton:
                    pt=plot.mapToScene(event.pos())
                    x=plot.getViewBox().mapSceneToView(pt).x()
                    self.pick(np.argmin(abs(self.frame[1]-x*1e6)))
                return True
            d['moved']=True
            offset=dx*d['scale']
            if d['button']==C.Qt.RightButton:
                lo,hi=d['bounds']
                self.p.setXRange(lo+offset,hi+offset,padding=0)
                return True
            lo,hi=d['bounds']
            hz=min(6e9,max(70e6,((lo+hi)/2+offset)*1e6))
            half=(hi-lo)/2
            self.p.setXRange(hz/1e6-half,hz/1e6+half,padding=0)
            self.fc.setValue(hz/1e6)
            if not end:
                self.preview.setText(f'中心  {hz/1e6:.6f} MHz')
            if end or time.monotonic()-d['last']>.14:
                d['last']=time.monotonic()
                self.tune(hz)
            return True
        view=plot.getViewBox()
        pt=plot.mapToScene(event.pos())
        if not view.sceneBoundingRect().contains(pt):return False
        if kind==C.QEvent.MouseMove and self.frame:
            x=view.mapSceneToView(pt).x()
            for line in self.cursors:
                line.setValue(x)
                line.show()
            f=self.frame[1]
            i=int(round((x*1e6-f[0])/(f[1]-f[0])))
            if 0<=i<len(f):
                self.preview.setText(f'{x:.6f} MHz    {self.frame[2][i]:.1f} dBFS    Δ {(x-self.frame[-1]/1e6)*1000:+.2f} kHz')
            return False
        if kind==C.QEvent.Wheel:
            if event.modifiers() & C.Qt.ShiftModifier:
                delta=event.angleDelta().y() or event.angleDelta().x()
                if delta:self.shift_band(delta/120)
                event.accept()
                return True
            if self.frame:
                lo,hi=self.p.viewRange()[0]
                x=view.mapSceneToView(pt).x()
                f=self.frame[1]
                left,right=f[0]/1e6,f[-1]/1e6
                span=min(right-left,max((right-left)*4/len(f),(hi-lo)*.78**(event.angleDelta().y()/120)))
                start=max(left,min(right-span,x-(x-lo)*span/(hi-lo)))
                self.p.setXRange(start,start+span,padding=0)
                event.accept()
                return True
        elif kind==C.QEvent.MouseButtonPress and event.button() in (C.Qt.LeftButton,C.Qt.RightButton) and self.frame:
            self.drag=dict(start=event.pos().x(),center=self.fc.value()*1e6,scale=view.viewPixelSize()[0],
                           bounds=self.p.viewRange()[0],last=time.monotonic(),button=event.button(),moved=False)
            if event.button()==C.Qt.LeftButton and (self.boxmode.isChecked() or event.modifiers() & C.Qt.ControlModifier):
                self.drag.update(box=True,anchor=view.mapSceneToView(pt).x())
                obj.setCursor(C.Qt.CrossCursor)
            else:
                obj.setCursor(C.Qt.ClosedHandCursor)
            return True
        elif kind==C.QEvent.MouseButtonDblClick and event.button()==C.Qt.LeftButton and self.frame:
            self.tune(view.mapSceneToView(pt).x()*1e6)
            return True
        return False
    def open_scan(self):
        self.silence()
        if self.rx and self.rx.isRunning():
            self.halt()
            self.start.setEnabled(False)
            self.scan.setEnabled(False)
            C.QTimer.singleShot(100,self.open_scan)
            return
        self.start.setEnabled(True)
        self.scan.setEnabled(True)
        self.survey.exec_()
    def halt(self):
        self.apply_timer.stop()
        if self.rx:
            self.rx.stop=True
            self.status.setText('已请求停止，保留最后一帧')
    def launch(self):
        if self.rx and self.rx.isRunning():
            self.halt()
            self.start.setEnabled(False)
            C.QTimer.singleShot(100,self.launch)
            return
        self.start.setEnabled(True)
        self.zoom_stack.clear()
        self.backzoom.setEnabled(False)
        self.clear()
        self.frame=None
        self.span=None
        self.spacing.reset()
        for l in (self.line,self.ref,self.high,self.dots,self.trace): l.clear()
        self.img.clear()
        self.label.setText('—')
        self.status.setText('正在初始化接收机…')
        self.rx=Receiver(self.settings())
        self.rx.info.connect(self.status.setText)
        self.rx.avg=self.avg.value()
        self.rx.start()
    def clear(self):
        self.base=None
        self.diff.setChecked(False)
        self.diff.setEnabled(False)
        self.history.clear()
        if self.rx: self.rx.reset=True
        self.render()
    def capture(self):
        if self.frame:
            self.base=self.frame[2].copy()
            self.diff.setEnabled(True)
            self.render()
    def home(self,*_):
        self.zoom_stack.clear()
        self.backzoom.setEnabled(False)
        if not self.frame:return
        x=self.frame[1]/1e6
        self.p.setXRange(x[0],x[-1],padding=0)
        self.p.setYRange(*((-20,40) if self.diff.isChecked() else (-130,0)),padding=0)
        self.render()
    def click(self,e,p):
        if self.frame and e.button()==C.Qt.LeftButton:
            v=p.getViewBox().mapSceneToView(e.scenePos()).x()
            self.pick(np.argmin(abs(self.frame[1]-v*1e6)))
    def pick(self,i):
        self.i=i
        self.history.clear()
        self.trace.clear()
        self.render()
    def refresh(self):
        if self.audio is not None and time.monotonic() >= self.until:
            self.player(None,None,0)
            self.audio=None
            self.play.setEnabled(True)
            self.play.setText('播放')

        if not self.rx:return
        self.rx.avg=self.avg.value()
        f=self.rx.latest
        if f is None or f is self.frame:return
        now,x,y,h,drops,m,cfg,tuned=f
        if tuned!=self.rx.target or cfg is not self.rx.requested:return
        keep_view=None
        if self.frame and cfg is not self.frame[-2]:
            old=self.frame
            if tuned==old[-1] and cfg[-1]==old[-2][-1]:
                self.focus_hz=old[1][self.i]
                if cfg[1]==old[-2][1]:keep_view=self.p.viewRange()[0]
                if not x[0]<=self.focus_hz<=x[-1]:self.focus_hz=tuned
            self.span=None
            self.frame=None
            self.base=None
            self.diff.setChecked(False)
            self.diff.setEnabled(False)
            self.history.clear()
            self.trace.clear()
        if self.frame and tuned!=self.frame[-1]:
            bounds=self.p.viewRange()[0]
            self.span=min(bounds[1]-bounds[0],self.rx.cfg[1]/1e6)
            self.frame=None
            self.base=None
            self.diff.setChecked(False)
            self.diff.setEnabled(False)
            self.history.clear()
            self.trace.clear()
            self.focus_hz=tuned
        first=self.frame is None
        self.frame=f
        if first:
            self.spacing.reset()
            self.i=int(np.argmax(y) if self.focus_hz is None else np.argmin(abs(x-self.focus_hz)))
            self.focus_hz=None
            if self.span is None:
                self.rows=np.full((160,min(len(y),2048)),-200,np.float32)
                self.water_anchor=x[0]
            else:
                # Shift only valid overlapping RF bins. Keep the subpixel residual.
                pitch=(x[1]-x[0])*len(y)/self.rows.shape[1]
                shift=round((x[0]-self.water_anchor)/pitch)
                if shift:
                    self.rows=np.roll(self.rows,-shift,axis=1)
                    if shift>0:self.rows[:,-shift:]=-200
                    else:self.rows[:,:-shift]=-200
                    self.water_anchor+=shift*pitch
            self.home()
            if keep_view:self.p.setXRange(*keep_view,padding=0)
            if self.span is not None:
                mid=self.fc.value() if self.drag and self.drag["moved"] else x[len(x)//2]/1e6
                self.p.setXRange(mid-self.span/2,mid+self.span/2,padding=0)
        self.rows[:-1]=self.rows[1:]
        self.rows[-1]=y.reshape(self.rows.shape[1],-1).max(axis=1)
        self.img.setImage(self.rows,levels=(self.floor.value(),self.floor.value()+self.range_db.value()))
        dx=x[1]-x[0]
        self.img.setRect(C.QRectF((x[0]-dx/2)/1e6,0,dx*len(x)/1e6,160))
        self.water.setYRange(0,160,padding=0)
        self.history.append((now,y[self.i]))
        while self.history[0][0]<now-30:self.history.popleft()
        t,v=np.array(self.history).T
        self.trace.setData(t-now,v)
        if self.rx.isRunning() and not self.rx.stop:
            _,_,g,port,n,demo=cfg
            self.status.setText(('模拟信号' if demo else 'B200  /  '+port)+(' · 分帧' if self.rx.cfg[1]>10e6 else ' · 连续')+f'    {x[n//2]/1e6:.6f} MHz    {dx*n/1e6:g} MS/s    {g} dB    Δf {dx:.1f} Hz    溢出 {drops}'+('    接近满量程' if m>.98 else ''))
        self.render()
    def render(self,*_):
        if not self.frame:return
        _,x,y,h,*_=self.frame
        x=x/1e6
        diff=self.diff.isChecked() and self.base is not None
        z=y-self.base if diff else y
        unit='Δ dB' if diff else 'dBFS'
        self.p.setLabel('left',unit)
        self.line.setData(x,z)
        if self.maxbox.isChecked():self.high.setData(x,h-self.base if diff else h)
        else:self.high.clear()
        if self.base is not None and not diff:self.ref.setData(x,self.base)
        else:self.ref.clear()
        peaks,props=find_peaks(z,prominence=self.prom.value(),distance=4)
        lo,hi=self.p.viewRange()[0]
        visible=(x[peaks]>=lo)&(x[peaks]<=hi)
        self.spacing.update(peaks[visible],unit,x,z,props['prominences'][visible])
        i=self.i
        self.mark.setValue(x[i])
        self.wmark.setValue(x[i])
        self.label.setText(f'M1  {x[i]:.6f} MHz  {y[i]:.1f} dBFS  ↑ {h[i]:.1f}'+(f'    Δ {y[i]-self.base[i]:+.2f} dB' if self.base is not None else ''))
    def save(self):
        if not self.frame:return
        name,_=W.QFileDialog.getSaveFileName(self,'导出','mic.csv','CSV (*.csv)')
        if not name:return
        _,x,y,h,*_=self.frame
        try:
            with open(name,'w',newline='') as f:
                w=csv.writer(f)
                w.writerow(['Hz','avg_dBFS','max_dBFS','baseline_dBFS','delta_dB','marker','demo','gain_dB','port'])
                for j,a in enumerate(x):
                    b=self.base
                    w.writerow([a,y[j],h[j],b[j] if b is not None else '',y[j]-b[j] if b is not None else '',int(j==self.i),self.frame[-2][-1],*self.frame[-2][2:4]])
        except OSError as e:W.QMessageBox.warning(self,'CSV',str(e))
    def sound(self):
        data=tone(self.a.value(),self.b.value(),self.t.value(),self.level.value())
        loop=self.loop.isChecked()
        self.audio=ctypes.create_string_buffer(data)
        # Keep the WAV buffer alive throughout asynchronous playback.
        if not self.player(self.audio,None,0x0007 | (8 if loop else 0)):
            self.audio=None
            W.QMessageBox.warning(self,'音频','无法播放，请检查默认音频输出设备')
            return
        self.until=float('inf') if loop else time.monotonic()+self.t.value()+.3
        self.play.setEnabled(False)
        self.play.setText('播放中')
    def silence(self):
        if self.audio is not None:
            self.player(None,None,0)
            self.until=0
    def closeEvent(self,e):
        self.silence()
        self.halt()
        if self.rx and not self.rx.wait(900):
            e.ignore()
            C.QTimer.singleShot(300,self.close)

if __name__=='__main__':
    app=W.QApplication(sys.argv)
    panel=Panel()
    panel.show()
    sys.exit(app.exec_())
