"""SiteCAD VLM. Local geometric survey + configurable vision review + editable DXF."""
import argparse, os, sys, traceback
from pathlib import Path
import shutil
import numpy as np
import ezdxf
from layout import save, read
from boundary import resolve, textured_path
from scene import Scene
from client import Client,endpoint
from vision import review, overlay, writepic, site_rgb
from measure import measure
from draw import draw

def options(argv=None):
    pre=argparse.ArgumentParser(add_help=False)
    pre.add_argument('--config',type=Path)
    boot,_=pre.parse_known_args(argv)
    p=argparse.ArgumentParser(parents=[pre],description='米制三维站点 → 图像复核 → DXF')
    p.add_argument('--input','--data',dest='input',type=Path,action='append',help='站点或数据根目录，可重复')
    p.add_argument('--out',type=Path,default=Path('results'))
    p.add_argument('--url','--vlm-url',default=os.environ.get('VLM_URL',''))
    p.add_argument('--model','--vlm-model',default=os.environ.get('VLM_MODEL',''))
    p.add_argument('--key-env',default='VLM_API_KEY',help='保存 Bearer 密钥的环境变量名')
    p.add_argument('--seed',type=Path,help='单站纹理 PLY 的围界配置')
    p.add_argument('--timeout',type=float,default=180.)
    p.add_argument('--max-tokens',type=int,default=4096,help='首次输出预算，0 表示始终省略此参数')
    p.add_argument('--max-tokens-cap',type=int,default=16384,help='截断重试时的自动扩容上限，0 禁止扩容')
    efforts=('auto','default','none','low','high','max')
    p.add_argument('--reasoning-effort',choices=efforts,default='auto',
                   help='auto 在 DeepSeek 官方接口使用 low，其余接口保持默认。none 关闭思考，default 不传参')
    p.add_argument('--retries',type=int,default=2)
    p.add_argument('--threshold',type=float,default=.60)
    p.add_argument('--max-side',type=int,default=1800)
    for key,help_text in [('offline','只做几何初测，不联网'),('no-photos','不发送无人机斜拍原片'),
                         ('json-mode','请求 JSON 模式'),('single-image','多图拼成单张'),
                         ('resume','仅复用同一地址、模型与请求内容已验证的结果'),
                         ('fixed-blockr','使用已保存的 BlockR 围界，校验源 PLY 指纹'),
                         ('probe','发送合成图测试服务，无需站点原图')]:
        p.add_argument('--'+key,action='store_true',help=help_text)
    inputs=[]
    if boot.config:
        conf=read(boot.config)
        if not isinstance(conf,dict):p.error('配置应为 JSON 对象')
        inputs=conf.pop('input',[])
        if isinstance(inputs,str):inputs=[inputs]
        known={a.dest for a in p._actions}-{'config','help','input'}
        for k,v in conf.items():
            if k not in known:p.error('未知配置项 '+k)
            if k in ('url','model') and not v:conf[k]=p.get_default(k)
            if type(p.get_default(k))==bool and type(v)!=bool:p.error(k+' 必须是布尔值')
        p.set_defaults(**conf)
    args=p.parse_args(argv)
    if args.reasoning_effort not in efforts:p.error('reasoning_effort 可选值为 '+', '.join(efforts))
    if not args.input:args.input=list(map(Path,inputs))
    if not (0<=args.threshold<=1 and 0<args.timeout<=3600 and 0<=args.retries<=8 and args.max_tokens>=0 and args.max_tokens_cap>=0 and 512<=args.max_side<=4096):
        p.error('参数范围错误，参见 README')
    if args.probe and args.offline:p.error('probe 和 offline 互斥')
    if not args.offline:
        if not args.url.strip() or not args.model.strip():p.error('请传入 --url 和 --model 或设置 --offline')
        endpoint(args.url)
    if not args.input and not args.probe:p.error('请提供 --input')
    return args

def discover(inputs):
    sites=[]
    def supported(p):
        if (p/'Lod'/'tileset.json').is_file() and (p/'mesh.ply').is_file():return True
        if not p.is_dir():return False
        try:textured_path(p);return True
        except ValueError:return False
    for raw in inputs:
        p=raw.resolve()
        if not p.is_dir():raise ValueError(f'找不到输入目录 {p}')
        if supported(p):found=[p]
        else:
            candidates=[d for folder in (p,p/'datasets') if folder.is_dir() for d in folder.iterdir() if d.is_dir()]
            found=sorted(d for d in candidates if supported(d))
        if not found:raise ValueError(f'未发现支持的站点 {p}')
        for d in found:
            if d not in sites:sites.append(d)
    if len({d.name.casefold() for d in sites})!=len(sites):raise ValueError('站点同名，请分开运行')
    return sites

def check(out,features,sc):
    doc=ezdxf.readfile(out/'layout.dxf')
    audit=doc.audit()
    if audit.errors or audit.fixes or doc.units!=6:raise ValueError('CAD 审计或单位检查失败')
    m=doc.modelspace()
    dims=[]
    for dim in m.query('DIMENSION'):
        t=next(q.dxf.text for q in dim.virtual_entities() if q.dxftype()=='MTEXT')
        if abs(float(t)-dim.get_measurement())>.00501:raise ValueError('尺寸文字与图元不一致')
        dims.append(t)
    if len(dims)<2:raise ValueError('缺失总尺寸')
    for e in features:
        p=e['xy']
        if not np.all(np.isfinite(p)) or p.min()<-.001 or np.any(p>sc.wh+.001):
            raise ValueError('存在越界图元 '+e['id'])
        if not np.allclose((p+sc.offset)@sc.fr['uv_to_mesh_xy'],e['mesh_xy']):raise ValueError('坐标不一致')
        if e['layer'] not in ('FENCE','CABLE','GATE'):
            if not any(v.dxf.layer==e['layer'] and len(v)==len(p) and np.allclose(np.array(v.get_points('xy')),p) for v in m.query('LWPOLYLINE')):
                raise ValueError('缺失轮廓 '+e['id'])
    save(out/'checks.json',dict(audit_errors=0,audit_fixes=0,dimensions=dims,units='m',features=len(features),entities=len(m)))

def destination(root,name,resume):
    out=root/name
    if out.exists():
        j=2
        while (root/(name+'_'+str(j))).exists():j+=1
        out=root/(name+'_'+str(j))
    out.mkdir(exist_ok=True,parents=True)
    return out

def run_site(d,out,args):
    print('处理',d,'→',out,flush=True)
    work=out/'work'
    work.mkdir(exist_ok=True)
    log=dict(site=d.name,status='running',mode='geometry_only' if args.offline else 'vision',model=None if args.offline else args.model)
    def report():
        save(out/'report.json',log)
    report()
    try:
        client=None if args.offline else Client(args,out/'calls')
        if client:log['stages']=client.used
        seed=None
        if not (d/'Lod').is_dir():
            manual=args.seed
            if (args.fixed_blockr or args.offline) and not manual and (d/'BlockR.ply').is_file():
                manual=Path(__file__).parent/'seeds/BlockR.json'
            seed=resolve(d,work,client,manual)
            save(work/'boundary_seed.json',seed)
            log['boundary']=seed['source']
        else:
            if args.seed:raise ValueError('--seed 只适用于纹理 PLY')
            log['boundary']='geometry'
        measure(d,work,seed)
        sc=Scene(work,args.threshold)
        sc.fr.update(site=d.name,vision=bool(client))
        save(out/'initial.json',read(work/'auto.json'))
        log.update(initial=len(sc.objects),dimensions=sc.wh)
        report()
        writepic(out/'initial_overlay.jpg',overlay(site_rgb(work,sc),sc,sc.objects.values()))
        if client:review(d,work,sc,client,not args.no_photos)
        features=sc.export(out)
        draw(out,work,features,sc.fr)
        writepic(out/'overlay.jpg',overlay(site_rgb(work,sc),sc,features,code=True))
        check(out,features,sc)
        rejected=[e for s in sc.log for e in s['edits'] if e['result'] not in ('accepted','removed')]
        warnings=[note for stage in sc.log for note in stage['notes']]
        if not any(e['layer']=='GATE' for e in features):warnings.append('未定位大门')
        if any(e.get('mode')=='unknown' for e in features):warnings.append('存在仅由缺口定位的门')
        if read(work/'fence.json').get('warning'):warnings.append(read(work/'fence.json')['warning'])
        if client and not any(e['result'] in ('accepted','removed') for s in sc.log for e in s['edits']):
            warnings.append('模型未产生有效编辑，请核查原始回复')
        log.update(status='ok',features=len(features),rejected=len(rejected),warnings=warnings)
        report()
        print('完成',len(features),'项，待核提示',len(warnings),'条，未采纳',len(rejected),'项',flush=True)
    except Exception as ex:
        (out/'error.txt').write_text(traceback.format_exc(),encoding='utf8')
        log.update(status='failed',error=str(ex))
        report()
        raise

def probe(args):
    from PIL import Image,ImageDraw
    out=destination(args.out,'probe',False)
    p=out/'probe.png'
    im=Image.new('RGB',(500,350),'white')
    ImageDraw.Draw(im).rectangle((105,45,393,290),fill='blue')
    im.save(p)
    def validate(o):
        if o.get('color')!='blue':raise ValueError('图像理解测试未通过')
    Client(args,out).ask('connection','画面中彩色图形是什么颜色？仅输出 {"color":"英文小写颜色名"}。',[p],validate)
    print('图像接口和 JSON 测试通过')

def main(argv=None):
    args=options(argv)
    if args.probe:probe(args);return 0
    sites=discover(args.input)
    if args.seed and len(sites)!=1:raise ValueError('--seed 仅可用于单站')
    failed=0
    for d in sites:
        out=destination(args.out,d.name,args.resume)
        if out.resolve()==d.resolve():raise ValueError('请将输出目录与输入目录分开')
        if args.resume and not args.offline:
            prior=[x for x in args.out.glob('*') if (x/'calls').is_dir() and (x/'report.json').is_file()
                   and x!=out and read(x/'report.json').get('site')==d.name]
            if prior:
                last=max(prior,key=lambda x:(x/'report.json').stat().st_mtime)
                for cache in (last/'calls').glob('*/validated.json'):
                    copy=out/'calls'/cache.parent.name/cache.name
                    copy.parent.mkdir(parents=True,exist_ok=True)
                    shutil.copyfile(cache,copy)
        try:run_site(d,out,args)
        except Exception as exc:
            failed+=1
            print('失败',d.name,exc,file=sys.stderr,flush=True)
    return int(failed>0)
if __name__=='__main__':sys.exit(main())

