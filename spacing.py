"""Peak differences over the visible spectrum, in FFT-bin units."""
import numpy as np
from scipy.fft import rfft, irfft, next_fast_len
from PyQt5 import QtCore as C, QtWidgets as W
import pyqtgraph as pg


def pretty(hz):
    scale,unit = (1e6,'MHz') if hz>=1e6 else (1e3,'kHz') if hz>=1000 else (1,'Hz')
    return f'{hz/scale:.6g} {unit}'


class Differences:
    """Count all unordered peak pairs without materializing an N by N array."""
    def __init__(self,indices,prominences):
        order=np.argsort(indices)
        self.peaks=np.asarray(indices,dtype=np.int32)[order]
        self.bins=np.empty(0,dtype=int)
        self.counts=self.means=self.scores=np.empty(0)
        self.estimate=None
        if len(self.peaks)<2:return
        pos=self.peaks-self.peaks[0]
        width=int(pos[-1])+1
        size=next_fast_len(2*width-1)
        # Saturate the weights so a single large carrier cannot dominate the result.
        weights=np.minimum(np.asarray(prominences)[order]/10.,1.)**2
        weights/=max(weights.max(),1e-12)
        self.weights=weights
        data=np.zeros((2,width))
        data[0,pos]=1
        data[1,pos]=weights
        spectrum=rfft(data,size)
        raw,weighted=irfft(spectrum.real**2+spectrum.imag**2,size)[:,:width]
        raw=np.rint(raw).astype(np.int64)
        raw[0]=0
        weighted[0]=0
        # Quantized equal spacings can occupy two neighboring bins. Assign each
        # measured lag to only one group. Begin with the strongest supported lag.
        occupied=np.flatnonzero(raw)
        taken=np.zeros(width+1,dtype=bool)
        groups=[]
        raw=np.r_[raw,0]
        weighted=np.r_[weighted,0.]
        for k in occupied[np.argsort(-weighted[occupied])]:
            if taken[k]:continue
            if k>1 and not taken[k-1] and weighted[k-1]>0 and raw[k-1] and (
                    taken[k+1] or not raw[k+1] or weighted[k-1]>=weighted[k+1]):
                a,b=k-1,k
            elif not taken[k+1] and raw[k+1]:
                a,b=k,k+1
            else:a=b=k
            taken[a:b+1]=True
            groups.append((a,b))
        a,b=np.array(groups).T
        second=(b!=a)
        counts=raw[a]+second*raw[b]
        support=weighted[a]+second*weighted[b]
        means=a+second*weighted[b]/np.maximum(support,1e-15)
        # Discount accidental matches expected from a random distribution of
        # peaks of the same weights. This is a ranking heuristic, not a p-value.
        overlap=(width-means)*2/(width*max(1,width-1))
        sq=weights**2
        expected=overlap*(weights.sum()**2-sq.sum())
        spread=np.sqrt(np.maximum(0,overlap*(sq.sum()**2-np.dot(sq,sq))))
        # Searching many lags raises the largest purely accidental match.
        margin=min(5.5,2.5+np.log1p(len(pos)/30)*.65)
        excess=np.maximum(0,support-expected-margin*spread)
        # A measured interval is better supported when its repetitions also
        # occur in the data. Never insert an unobserved divisor as a candidate.
        evidence=np.zeros(width+4)
        evidence[a]=excess
        evidence[b]=excess
        nearby=np.maximum.reduce([np.roll(evidence,1),evidence,np.roll(evidence,-1)])
        scores=excess.copy()
        for m in range(2,6):
            lag=np.rint(means*m).astype(int)
            valid=(lag<width)&(excess>0)
            scores[valid]+=np.minimum(excess[valid],nearby[lag[valid]])/m
        repeated=counts>=2
        # Keep every measured difference accessible, including singletons.
        rank=np.lexsort((means,-counts,-np.round(scores,7),~repeated))
        self.bins=np.column_stack((a,b))[rank]
        self.counts=counts[rank]
        self.means=means[rank]
        self.scores=scores[rank]
        # Strongly populated spectra need more evidence than a lone
        # fluctuation. Low-confidence differences remain in the drop-down.
        floor=min(2.,.002*len(pos))
        if self.counts[0]>=2 and self.scores[0]>floor:self.estimate=self.means[0]

    def pairs(self,index):
        lo,hi=self.bins[index]
        a=self.peaks
        j=np.searchsorted(a,a+lo)
        valid=np.flatnonzero(j<len(a))
        valid=valid[a[j[valid]]-a[valid]<=hi]
        return a[valid],a[j[valid]]


class PeakModel(C.QAbstractTableModel):
    """Qt asks for only the rows in view, even with thousands of peaks."""
    def __init__(self,owner):
        super().__init__(owner.table)
        self.owner=owner
        self.x=self.z=np.empty(0)
        self.unit='dBFS'

    def rowCount(self,parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.owner.ids)

    def columnCount(self,parent=C.QModelIndex()):return 2

    def headerData(self,col,orientation,role=C.Qt.DisplayRole):
        if role==C.Qt.DisplayRole and orientation==C.Qt.Horizontal:
            return ('频率 MHz',self.unit)[col]

    def flags(self,index):
        flags=super().flags(index)
        if index.column()==0:flags|=C.Qt.ItemIsUserCheckable
        return flags

    def data(self,index,role=C.Qt.DisplayRole):
        if not index.isValid() or index.row()>=len(self.owner.ids):return
        i=int(self.owner.ids[index.row()])
        if role==C.Qt.CheckStateRole and not index.column():
            return C.Qt.Checked if i in self.owner.checked else C.Qt.Unchecked
        if role==C.Qt.DisplayRole:
            return f'{self.z[i]:.2f}' if index.column() else f'{self.x[i]:.6f}'

    def setData(self,index,value,role):
        if role!=C.Qt.CheckStateRole or index.column()!=0:return False
        i=int(self.owner.ids[index.row()])
        self.owner.lock(True)
        if value==C.Qt.Checked:self.owner.checked.add(i)
        else:self.owner.checked.discard(i)
        self.owner.invalidate()
        self.owner.host.render()
        return True

    def update(self,ids,unit,x,z):
        changed=len(ids)!=len(self.owner.ids)
        if changed:self.beginResetModel()
        self.owner.ids=ids
        self.owner.host.ids=ids
        self.x,self.z=x,z
        if self.unit!=unit:
            self.unit=unit
            self.headerDataChanged.emit(C.Qt.Horizontal,1,1)
        if changed:self.endResetModel()
        elif len(ids):self.dataChanged.emit(self.index(0,0),self.index(len(ids)-1,1))


class IntervalModel(C.QAbstractListModel):
    def __init__(self,owner):
        super().__init__(owner.combo)
        self.owner=owner
        self.results=Differences([],[])
        self.step=0

    def rowCount(self,parent=C.QModelIndex()):
        return 0 if parent.isValid() else len(self.results.means)+1

    def data(self,index,role=C.Qt.DisplayRole):
        i=index.row()-1
        if role==C.Qt.DisplayRole:
            if i<0:return '选择间距'
            if i<len(self.results.means):
                return f'{pretty(self.results.means[i]*self.step)} ×{self.results.counts[i]}'
        if role==C.Qt.ToolTipRole and 0<=i<len(self.results.means):
            a,b=self.results.pairs(i)
            x=self.owner.model.x
            rows=[f'{x[j]:.6f} → {x[k]:.6f} MHz' for j,k in zip(a[:12],b[:12])]
            if len(a)>12:rows.append(f'共 {len(a)} 对')
            return '\n'.join(rows)

    def replace(self,results,step):
        with C.QSignalBlocker(self.owner.combo):
            self.beginResetModel()
            self.results,self.step=results,step
            self.endResetModel()
            self.owner.combo.setCurrentIndex(0)


class PeakSpacing:
    def __init__(self,host,side):
        self.host=host
        self.table=host.table
        self.ids=np.array([],dtype=int)
        self.checked=set()
        self.locked=False
        self.dirty=True
        self.last_time=-1
        self.last_frame=None
        self.bounds=None
        self.model=PeakModel(self)
        self.table.setModel(self.model)
        self.table.horizontalHeader().setSectionResizeMode(W.QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(0,W.QHeaderView.Fixed)
        self.table.setColumnWidth(0,145)
        self.table.verticalHeader().setMinimumSectionSize(23)
        self.table.verticalHeader().setDefaultSectionSize(26)
        self.table.horizontalHeader().setFixedHeight(26)
        self.table.setMinimumHeight(115)
        self.table.setSelectionBehavior(W.QAbstractItemView.SelectRows)
        self.table.setStyleSheet('QTableView{font:14px Consolas;background:#0c1624;border:none} QTableView::indicator{width:16px;height:16px}')
        self.table.setToolTip('默认统计可见频段内所有检测峰。勾选后仅统计所选峰。')
        self.table.clicked.connect(lambda index:host.pick(self.ids[index.row()]))
        self.combo=W.QComboBox()
        self.combo.setMinimumContentsLength(8)
        self.combo.setStyleSheet('QComboBox{font:13px Consolas;padding:3px}')
        self.combo.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setSizePolicy(W.QSizePolicy.Ignored,W.QSizePolicy.Fixed)
        self.combo.setToolTip('实测峰对频差，按重复性评分排序。× 后为匹配峰对数。')
        self.intervals=IntervalModel(self)
        self.combo.setModel(self.intervals)
        self.combo.view().setMinimumWidth(260)
        self.combo.view().setUniformItemSizes(True)
        self.combo.view().setVerticalScrollMode(W.QAbstractItemView.ScrollPerPixel)
        self.combo.setMaxVisibleItems(14)
        self.combo.currentIndexChanged.connect(self.choose)
        self.live=W.QPushButton('固定峰表')
        self.live.setMinimumWidth(72)
        self.live.clicked.connect(self.toggle)
        self.summary=W.QLabel('等待检测峰')
        self.summary.setStyleSheet('color:#42e4cc;font:13px "Microsoft YaHei UI"')
        self.summary.setMinimumWidth(1)
        self.summary.setToolTip('全部峰对均计数。自动估计综合峰突出度、重复次数与多次重复的支持，候选均来自实际峰对。')
        row=W.QHBoxLayout()
        row.addWidget(W.QLabel('峰间距'))
        row.addWidget(self.combo,1)
        row.addWidget(self.live)
        side.addLayout(row)
        side.addWidget(self.summary)
        self.live.setEnabled(False)
        self.combo.setEnabled(False)

    def attach(self,plot):
        color='#64ffbf'
        self.links=pg.PlotCurveItem(pen=pg.mkPen(color,width=2),connect='finite')
        self.guides=pg.PlotCurveItem(pen=pg.mkPen(color,style=C.Qt.DashLine),connect='finite')
        self.rings=pg.ScatterPlotItem(size=12,pen=pg.mkPen(color,width=2),brush=None)
        self.faint=pg.ScatterPlotItem(size=4,pen=None,brush=pg.mkBrush(100,255,191,100))
        self.caption=pg.TextItem(color=color,fill=pg.mkBrush(9,22,36,235),anchor=(.5,1))
        for item in (self.faint,self.links,self.guides,self.rings,self.caption):
            item.setZValue(10)
            plot.addItem(item,ignoreBounds=True)
        self.caption.hide()
        plot.getViewBox().sigXRangeChanged.connect(self.view_changed)

    def view_changed(self,*_):
        if self.host.frame and not self.host.drag:
            self.host.render()

    def lock(self,value):
        self.locked=value
        self.live.setText('恢复实时' if value else '固定峰表')
        self.live.setStyleSheet('color:#ffbd62' if value else '')

    def toggle(self):
        if self.locked:
            self.reset()
            self.host.render()
        elif len(self.ids):self.lock(True)

    def invalidate(self):
        self.dirty=True
        self.clear_marks()

    def reset(self,*_):
        self.lock(False)
        self.checked.clear()
        self.bounds=None
        self.invalidate()
        self.combo.hidePopup()
        self.intervals.replace(Differences([],[]),0)
        self.model.update(np.empty(0,dtype=int),'dBFS',np.empty(0),np.empty(0))
        self.combo.setEnabled(False)
        self.live.setEnabled(False)
        self.summary.setText('等待检测峰')

    def choose(self,i):
        if i>0:self.lock(True)
        self.host.render()

    def update(self,ids,unit,x,z,prom):
        bounds=tuple(self.host.p.viewRange()[0])
        if self.bounds!=bounds:
            if self.locked:self.reset()
            self.bounds=bounds
            self.dirty=True
        now=self.host.frame[0]
        # Leave the menu stable while the user is choosing an interval.
        stopped=self.host.rx.stop or not self.host.rx.isRunning()
        due=now-self.last_time>=.25 or (stopped and self.host.frame is not self.last_frame)
        if self.dirty or (due and not self.locked and not self.combo.view().isVisible()):
            if not self.locked:
                rank=np.argsort(-z[ids])
                self.model.update(ids[rank],unit,x,z)
                self.prom=prom[rank]
            use=np.isin(self.ids,list(self.checked)) if self.checked else slice(None)
            peaks=self.ids[use]
            results=Differences(peaks,self.prom[use])
            self.intervals.replace(results,(x[1]-x[0])*1e6)
            self.live.setEnabled(bool(len(self.ids)))
            self.combo.setEnabled(len(peaks)>1)
            self.last_frame=self.host.frame
            self.last_time=now
            self.dirty=False
            source=f'勾选 {len(peaks)} 峰' if self.checked else f'{len(peaks)} 峰'
            if results.estimate is not None:
                desc=f'估计 {pretty(results.estimate*self.intervals.step)}'
            elif len(peaks)==2:desc=f'间距 {pretty(results.means[0]*self.intervals.step)}'
            elif len(peaks)<2:desc='至少需要两个峰'
            else:desc='暂无明确重复间距'
            self.summary.setText(f'{source}  ·  {desc}')
        else:self.model.update(self.ids,unit,x,z)
        # Keep dense spectra readable. Marker thinning never affects statistics.
        if len(self.ids)>250:
            col=np.floor((x[self.ids]-bounds[0])*self.host.p.width()/max(1e-12,bounds[1]-bounds[0])/9)
            dots=self.ids[np.unique(col,return_index=True)[1]]
        else:dots=self.ids
        self.host.dots.setData(x[dots],z[dots])
        self.draw(x,z)

    def clear_marks(self):
        self.links.clear()
        self.guides.clear()
        self.rings.clear()
        self.faint.clear()
        self.caption.hide()

    def draw(self,x,z):
        i=self.combo.currentIndex()-1
        if i<0:
            if self.caption.isVisible():self.clear_marks()
            return
        results=self.intervals.results
        a,b=results.pairs(i)
        if not len(a):return self.clear_marks()
        total=len(a)
        # For crowded data all matches remain marked. Size and contrast
        # distinguish prominent pairs from incidental low-prominence pairs.
        if total>max(15,self.host.p.width()/22):
            w=results.weights
            strength=w[np.searchsorted(results.peaks,a)]*w[np.searchsorted(results.peaks,b)]
            strong=strength>=max(.02,.1*strength.max())
            dim=np.unique(np.r_[a[~strong],b[~strong]])
            self.faint.setData(x[dim],z[dim])
            a,b=a[strong],b[strong]
        else:self.faint.clear()
        ends=np.unique(np.r_[a,b])
        lo,hi=self.host.p.viewRange()[0]
        low,high=self.host.p.viewRange()[1]
        y=high-.235*(high-low)
        dy=.022*(high-low)
        lines=np.column_stack((x[a],x[a],x[b],x[b],np.full(len(a),np.nan)))
        if len(a):
            self.links.setData(lines.ravel(),np.tile([y-dy,y,y,y-dy,np.nan],len(a)),connect='finite')
        else:self.links.clear()
        gx=np.column_stack((x[ends],x[ends],np.full(len(ends),np.nan)))
        gy=np.column_stack((np.full(len(ends),y),z[ends],np.full(len(ends),np.nan)))
        if len(a):self.guides.setData(gx.ravel(),gy.ravel(),connect='finite')
        else:self.guides.clear()
        self.rings.setData(x[ends],z[ends])
        note=f'  ·  高亮 {len(a)} 对' if len(a)<total else ''
        self.caption.setText(f'Δf  {pretty(results.means[i]*self.intervals.step)}  × {total}{note}')
        self.caption.setPos((lo+hi)/2,y)
        self.caption.show()
