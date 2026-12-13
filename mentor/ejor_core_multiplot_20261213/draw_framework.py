from pathlib import Path
from reportlab.pdfgen.canvas import Canvas
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from math import hypot
import os
for name,font in [('T','times'),('B','timesbd')]:
    pdfmetrics.registerFont(TTFont(name,str(Path(os.getenv('TNR_DIR','C:/Windows/Fonts')) / (font+'.ttf'))))
W,H=484,360
name='elicitation_framework.pdf'
if Path(name).exists(): raise FileExistsError(name)
c=Canvas(name,pagesize=(W,H),pageCompression=1,invariant=1,initialFontName='T',initialFontSize=11)
c.setTitle("Coordinated preference elicitation")
c.setAuthor("")
c.setLineWidth(.76)
c.setLineJoin(1)
def label(x,y,words,sz=11.4,maxw=500,font='T'):
    lines=words.split('\n')
    for j,s in enumerate(lines):
        assert pdfmetrics.stringWidth(s,font,sz)<maxw, s
        c.setFont(font,sz)
        c.drawCentredString(x,H-y-sz*(.31+1.10*(j-(len(lines)-1)/2)),s)
def box(x,y,w,h,words,rounded=False):
    c.roundRect(x-w/2,H-y-h/2,w,h,h/2 if rounded else 0)
    label(x,y,words,maxw=w-8,font='B' if rounded else 'T')
def path(*points,arr=True):
    p=c.beginPath()
    p.moveTo(points[0][0],H-points[0][1])
    for x,y in points[1:]:p.lineTo(x,H-y)
    c.drawPath(p)
    if not arr:return
    a,b=points[-2]
    d=hypot(x-a,y-b)
    vx,vy=(x-a)/d,(y-b)/d
    p=c.beginPath()
    p.moveTo(x,H-y)
    for t in [2.3,-2.3]: p.lineTo(x-5.6*vx+t*vy,H-y+5.6*vy+t*vx)
    p.close()
    c.drawPath(p,stroke=0,fill=1)
def diamond(x,y,w,h,words):
    path((x,y-h/2),(x+w/2,y),(x,y+h/2),(x-w/2,y),(x,y-h/2),arr=False)
    label(x,y,words,11.2,w*.65)
C,L,R=242,113,371
box(C,14,68,21,'Start',True)
path((C,24.5),(C,37))
box(C,53,300,32,"Specify the group decision and the opinions per task\nRecord eligibility, fees, staffing and workload limits")
path((C,69),(C,81))
diamond(C,105,178,48,"Same eligible panel\nfor every task?")
path((153,105),(L,105),(L,142))
path((331,105),(R,105),(R,142))
label(131,96,'Yes',10.6)
label(352,96,'No',10.6)
box(L,158,212,32,"List reviewer subsets and retain counts\nthat satisfy all resource limits")
box(R,158,212,32,"Link the draws across tasks using\nthe eligible reviewers for each task")
for x in (L,R):path((x,174),(x,189))
box(L,205,212,32,"Solve the count program for each\nadmissible reservation")
box(R,205,212,32,"Check joint selection probabilities,\nworkloads and staffing for each policy")
path((L,221),(L,234),(R,234),(R,221),arr=False)
path((C,234),(C,246))
diamond(C,266,164,40,"Feasible plan found?")
path((160,266),(L-18,266),(L-18,299))
path((324,266),(R+18,266),(R+18,299))
label(130,257,'Yes',10.6)
label(354,257,'No',10.6)
box(L-18,313,180,28,"Select a policy and reserve places")
box(R+18,313,180,28,"Revisit limits or extend the search")
path((L-18,327),(L-18,337))
box(L-18,347,180,20,'Draw a route and send requests',True)
path((R+18,327),(R+18,337))
box(R+18,347,180,20,'Defer invitations',True)
c.showPage()
c.save()
