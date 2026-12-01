"""Isolated, opt-in rlin archive primitives. No production ORM or training hooks."""
from collections import Counter
from dataclasses import dataclass, asdict
from datetime import datetime, timezone, timedelta
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import shutil
import sqlite3
import time
from urllib.parse import urlparse

VERSION='rlin-archive-v1'
QC_VERSION='rlin-event-qc-v2-native'
TABLES=('source_tournaments','source_series','source_maps','source_teams','source_players',
        'canonical_team_links','canonical_player_links','pandascore_match_links',
        'pandascore_game_links','matching_evidence','matching_review_queue')


def stamp():return datetime.now(timezone.utc).isoformat()


def instant(value):
    dt=datetime.fromisoformat(value.replace('Z','+00:00'))
    if dt.tzinfo is None:raise ValueError('Explicit timezone required')
    return dt.astimezone(timezone.utc)


def sha(data):return hashlib.sha256(data).hexdigest()


def encoded(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False)


def atomic_json(path,obj):
    path=Path(path);tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(encoded(obj),encoding='utf-8')
    for attempt in range(8):
        try:tmp.replace(path);return
        except PermissionError:
            if attempt==7:raise
            time.sleep(min(.05*2**attempt,.5))


def catalog_from_html(html,event_id):
    """Read public Next.js page hydration, never eval JavaScript or guess map slots."""
    chunks=[]
    for match in re.finditer(r'self\.__next_f\.push\((.*?)\)</script>',html,re.S):
        try:
            value=json.loads(match[1])
            if len(value)>1 and isinstance(value[1],str):chunks.append(value[1])
        except (ValueError,TypeError):continue
    found=[]
    def walk(value):
        if isinstance(value,dict):
            if isinstance(value.get('events'),list) and isinstance(value.get('series'),list):found.append(value)
            else:
                for v in value.values():walk(v)
        elif isinstance(value,list):
            for v in value:walk(v)
    for line in ''.join(chunks).splitlines():
        try:walk(json.loads(line.split(':',1)[1]))
        except (ValueError,IndexError):continue
    if len(found)!=1:raise ValueError('Unrecognized catalog schema; preserve snapshot and review')
    props=found[0];event=next((e for e in props['events'] if str(e['eventId'])==str(event_id)),None)
    if event is None:raise ValueError('Event ID not present in catalog')
    return dict(schema_version=VERSION,event=event,events=props['events'],series=props['series'],
                snapshot_sha256=sha(html.encode()),observed_at=stamp())


def tier_segment(value,mapping=None):
    return (mapping or {'S':'Tier 1','A':'Tier 1','B':'Tier 2','C':'Tier 3','D':'excluded'}).get(str(value).upper(),'tier_unverified')


class Archive:
    """Dedicated metadata SQLite. Refuse baseline files BEFORE schema mutations."""
    def __init__(self,path):
        self.path=Path(path).resolve()
        if self.path==Path('data/cs2.db').resolve():raise ValueError('Refusing production database')
        if self.path.exists():
            with sqlite3.connect(self.path.as_uri()+'?mode=ro',uri=True) as c:
                names={r[0] for r in c.execute("select name from sqlite_master where type='table'")}
            if names & {'matches','predictions','model_runs','raw_matches'}:raise ValueError('Refusing baseline database')
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.db=sqlite3.connect(self.path);self.db.row_factory=sqlite3.Row
        for table in (*TABLES,'blobs'):
            self.db.execute(f'create table if not exists {table}(id text primary key,body text not null)')
        self.db.execute('create table if not exists download_log(id integer primary key,source_id text,status text,detail text,at text)')
        self.db.execute('create table if not exists traffic(id integer primary key check(id=1),bytes integer not null)')
        self.db.execute('insert or ignore into traffic values(1,0)');self.db.commit()
    def __enter__(self):return self
    def __exit__(self,*args):self.db.close()
    def put(self,table,key,body):
        if table not in (*TABLES,'blobs'):raise ValueError('Unknown table')
        self.db.execute(f'insert into {table} values(?,?) on conflict(id) do update set body=excluded.body',(str(key),encoded(body)));self.db.commit()
    def rows(self,table):
        if table=='download_log':return [dict(r) for r in self.db.execute('select * from download_log order by id')]
        if table not in (*TABLES,'blobs'):raise ValueError('Unknown table')
        return [json.loads(r['body']) for r in self.db.execute(f'select body from {table} order by id')]
    def log(self,key,status,detail):
        self.db.execute('insert into download_log(source_id,status,detail,at) values(?,?,?,?)',(key,status,detail,stamp()));self.db.commit()
    def index(self,catalog):
        event=catalog['event'];eid=str(event['eventId']);self.put('source_tournaments',eid,event)
        previous={r['id']:r for r in self.rows('source_maps')}
        for series in catalog['series']:
            sid=str(series['id']);body={**series,'tournament_id':eid,'indexed_at':catalog['observed_at'],'tier':'tier_unverified'}
            self.put('source_series',sid,body)
            for item in series.get('maps',[]):
                mid=str(item['matchId']);old=previous.get(mid,{})
                self.put('source_maps',mid,{**old,**item,'id':mid,'series_id':sid,'tournament_id':eid,
                    'teams':[series.get('team1'),series.get('team2')],'series_time':series.get('matchTime'),
                    'indexed':True,'first_observed_at':old.get('first_observed_at',catalog['observed_at']),
                    'replay_url':'https://cs.rlin.dev/viewer?match='+mid,'score_orientation':'unverified'})
    def coverage(self,as_of=None):
        now=instant(as_of) if as_of else datetime.now(timezone.utc);maps=self.rows('source_maps')
        groups={k:{} for k in ('tiers','tournaments','months','teams')}
        for m in maps:
            date=datetime.fromtimestamp(m['series_time'],timezone.utc) if m.get('series_time') else None
            vals={'tiers':[m.get('tier','tier_unverified')],'tournaments':[m['tournament_id']],
                  'months':[date.strftime('%Y-%m') if date else 'unknown'],'teams':m.get('teams',[])}
            for group,keys in vals.items():
                for key in keys:
                    b=groups[group].setdefault(str(key),{'indexed':0,'downloaded':0,'ml_ready':0})
                    b['indexed']+=1;b['downloaded']+=bool(m.get('downloaded'));b['ml_ready']+=bool(m.get('ml_ready'))
        return dict(schema_version=VERSION,as_of=now.isoformat(),indexed_maps=len(maps),
            tournaments=len(self.rows('source_tournaments')),series=len(self.rows('source_series')),
            **{k:sum(bool(m.get(k)) for m in maps) for k in ('downloaded','parsed','event_qc_passed','series_matched','map_matched','independent_verified','tier_verified','ml_ready')},
            recent={str(days):sum(bool(m.get('series_time')) and now-timedelta(days=days)<=datetime.fromtimestamp(m['series_time'],timezone.utc)<now for m in maps) for days in (30,90,180)},
            groups=groups,verified_rolling_examples=0,
            rolling_note='No training builder enabled; requires independently admitted maps and dated target/roster/availability')


def decode_payload(raw,max_decoded_bytes=256_000_000):
    import msgpack
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(raw)) as stream:
            data=stream.read(max_decoded_bytes+1)
        if len(data)>max_decoded_bytes:raise ValueError('Decoded byte budget exceeded')
        obj=msgpack.unpackb(data,raw=False,strict_map_key=False)
    except (OSError,EOFError,msgpack.UnpackException,TypeError) as exc:raise ValueError('Invalid gzip/MessagePack') from exc
    if not isinstance(obj,dict) or not isinstance(obj.get('rounds'),list) or not obj.get('map'):raise ValueError('Unrecognized payload schema')
    return obj


def export_parquet(raw,folder):
    """Lossless group containers: binary MessagePack values preserve unknown fields,
    integer widths, bytes, nesting and nulls. No inferred positions/engagements.
    """
    import msgpack
    import pyarrow as pa
    import pyarrow.parquet as pq
    folder=Path(folder);obj=decode_payload(raw);digest=sha(raw)
    if (folder/'manifest.json').exists():
        manifest=json.loads((folder/'manifest.json').read_text())
        if manifest['raw_sha256']!=digest:raise ValueError('Refusing different parse result')
        for name,h in manifest['files'].items():
            if sha((folder/name).read_bytes())!=h:raise ValueError('Parquet integrity mismatch')
        return manifest
    folder.mkdir(parents=True,exist_ok=True)
    if any(folder.iterdir()):raise ValueError('Incomplete parse directory; use a new output directory')
    (folder/'original.msgpack.gz').write_bytes(raw)
    pack=lambda value:msgpack.packb(value,use_bin_type=True)
    header=[{'key':k,'value':pack(v)} for k,v in obj.items() if k!='rounds']
    pq.write_table(pa.Table.from_pylist(header,schema=pa.schema([('key',pa.string()),('value',pa.binary())])),folder/'header.parquet',compression='zstd')
    fields={key for r in obj['rounds'] for key in r}
    group_manifest={}
    for key in sorted(fields):
        file='group_'+sha(key.encode())[:16]+'.parquet';group_manifest[key]=file
        rows=[dict(round_index=i,value=pack(r[key])) for i,r in enumerate(obj['rounds']) if key in r]
        pq.write_table(pa.Table.from_pylist(rows,schema=pa.schema([('round_index',pa.int32()),('value',pa.binary())])),folder/file,compression='zstd')
    manifest=dict(schema_version=VERSION,raw_sha256=digest,rounds=len(obj['rounds']),groups=group_manifest,
        root_keys=list(obj),files={p.name:sha(p.read_bytes()) for p in folder.iterdir() if p.is_file()})
    atomic_json(folder/'manifest.json',manifest);return manifest


def restore_parquet(folder):
    import msgpack
    import pyarrow.parquet as pq
    folder=Path(folder);m=json.loads((folder/'manifest.json').read_text())
    for file,h in m['files'].items():
        if Path(file).name!=file or sha((folder/file).read_bytes())!=h:raise ValueError('Parquet checksum mismatch')
    unpack=lambda data:msgpack.unpackb(data,raw=False,strict_map_key=False)
    obj={r['key']:unpack(r['value']) for r in pq.read_table(folder/'header.parquet').to_pylist()};obj['rounds']=[{} for _ in range(m['rounds'])]
    for key,file in m['groups'].items():
        if Path(file).name!=file:raise ValueError('Unsafe manifest path')
        for r in pq.read_table(folder/file).to_pylist():obj['rounds'][r['round_index']][key]=unpack(r['value'])
    return obj


@dataclass
class Rights:
    reference:str
    reviewed_by:str
    expires_at:str
    purposes:list
    max_traffic_bytes:int
    max_disk_bytes:int
    min_interval:float=1
    scope:str='archive'
    max_maps:int|None=None
    allowed_map_ids:list|None=None
    def validate(self):
        if self.scope=='archive':needed={'automated_export','local_storage','ml_research','odds_comparison'}
        elif self.scope=='research_pilot':
            needed={'automated_pilot_download','local_storage','ml_research'}
            ids=self.allowed_map_ids or []
            if not self.max_maps or not 1<=self.max_maps<=20 or not 1<=len(ids)<=self.max_maps or len(ids)!=len(set(ids)):
                raise PermissionError('Research pilot requires an explicit unique whitelist of at most20 maps')
        elif self.scope=='research_archive':
            needed={'automated_research_export','local_storage','ml_research'}
            ids=self.allowed_map_ids or []
            if not self.max_maps or not 1<=self.max_maps<=844 or not 1<=len(ids)<=self.max_maps or len(ids)!=len(set(ids)):
                raise PermissionError('Research archive requires an explicit whitelist of at most844 maps')
        else:raise PermissionError('Unknown permission scope')
        if not self.reference or not self.reviewed_by or not needed.issubset(self.purposes) or instant(self.expires_at)<=datetime.now(timezone.utc):raise PermissionError('Export rights not verified')
        if min(self.max_traffic_bytes,self.max_disk_bytes)<=0 or self.min_interval<1:raise ValueError('Explicit positive resource/rate limits required')
    def authorize_map(self,key):
        self.validate()
        if self.scope in ('research_pilot','research_archive') and key not in self.allowed_map_ids:raise PermissionError('Map outside approved research scope')


class Downloader:
    def __init__(self,archive,root,http=None,sleep=time.sleep):
        import requests
        self.archive=archive;self.root=Path(root).resolve();self.http=http or requests.Session();self.sleep=sleep
    def partial_path(self,key):return self.root/'partial'/(sha(key.encode())+'.part')
    def metadata(self,key,rights,budget):
        """Resolve one explicitly indexed map only after the export agreement gate."""
        if rights is None:raise PermissionError('No agreement for automated metadata resolution')
        rights.authorize_map(key)
        if not re.fullmatch(r'hltv-\d+-m\d+',key):raise ValueError('Invalid source map ID')
        if budget<=0 or budget>rights.max_traffic_bytes:raise ValueError('Invalid traffic budget')
        if any(r['status']=='access_denied' and r['detail']==rights.reference for r in self.archive.rows('download_log')):raise PermissionError('Source access denied')
        self.sleep(rights.min_interval)
        response=self.http.get('https://cs.rlin.dev/api/matches/'+key,headers={'Accept-Encoding':'identity'},stream=True,timeout=(10,30),allow_redirects=False)
        try:
            if response.status_code in (401,403):
                self.archive.log(key,'access_denied',rights.reference);raise PermissionError('Metadata access denied; stopping source')
            if response.status_code!=200:raise ValueError('Metadata HTTP '+str(response.status_code))
            result=bytearray()
            for chunk in response.iter_content(65536):
                used=self.archive.db.execute('select bytes from traffic where id=1').fetchone()[0]+len(chunk)
                self.archive.db.execute('update traffic set bytes=? where id=1',(used,));self.archive.db.commit()
                if used>budget or len(result)+len(chunk)>2_000_000:raise ValueError('Metadata byte budget exceeded')
                result.extend(chunk)
            obj=json.loads(result)
            if obj.get('matchId')!=key:raise ValueError('Metadata identity mismatch')
            return obj
        finally:response.close()
    def fetch(self,key,url,rights,budget):
        import requests
        if rights is None:raise PermissionError('Batch download disabled: no export agreement')
        rights.authorize_map(key)
        if budget<=0 or budget>rights.max_traffic_bytes:raise ValueError('Explicit traffic budget exceeds agreement')
        if urlparse(url).scheme!='https' or urlparse(url).hostname!='videoscdn-cs.rlin.dev' or urlparse(url).username:raise ValueError('Unapproved payload URL')
        if any(r['status']=='access_denied' and r['detail']==rights.reference for r in self.archive.rows('download_log')):raise PermissionError('Access denied; owner/access review required')
        for item in self.archive.rows('blobs'):
            if item['id']==key and item['url']==url:
                path=Path(item['path'])
                if path.exists() and sha(path.read_bytes())==item['sha256']:return item
        part=self.partial_path(key);part.parent.mkdir(parents=True,exist_ok=True);etag=part.with_suffix('.etag')
        if part.exists() and not etag.exists():part.unlink()
        offset=part.stat().st_size if part.exists() else 0
        headers={'Accept-Encoding':'identity'}
        if offset:headers.update(Range=f'bytes={offset}-',**{'If-Range':etag.read_text()})
        try:
            for attempt in range(3):
                self.sleep(rights.min_interval)
                try:response=self.http.get(url,headers=headers,stream=True,timeout=(10,30),allow_redirects=False)
                except requests.RequestException:
                    if attempt==2:raise RuntimeError('Network retries exhausted') from None
                    self.sleep(2**attempt);continue
                if response.status_code not in (429,500,502,503,504):break
                delay=float(response.headers.get('Retry-After',2**attempt));response.close()
                if attempt==2 or delay>60:raise RuntimeError('Rate/server limit; resume later')
                self.sleep(max(0,delay))
            if response.status_code in (401,403):
                self.archive.log(key,'access_denied',rights.reference);raise PermissionError('Access denied; stopping source download')
            if response.status_code not in (200,206):raise ValueError('Payload HTTP '+str(response.status_code))
            length=response.headers.get('Content-Length')
            if length is None or not length.isdigit():raise ValueError('Known Content-Length required for bounded download')
            length=int(length)
            used=self.archive.db.execute('select bytes from traffic where id=1').fetchone()[0]
            if used+length>budget:raise ValueError('Traffic budget exceeded before body download')
            if response.status_code==206:
                match=re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',response.headers.get('Content-Range',''))
                if not offset or not match or int(match[1])!=offset:raise ValueError('Invalid resume range')
                if response.headers.get('ETag')!=etag.read_text():raise ValueError('Resume validator changed')
            else:offset=0
            if response.headers.get('ETag'):etag.write_text(response.headers['ETag'])
            with part.open('ab' if offset else 'wb') as handle:
                disk=sum(p.stat().st_size for p in self.root.rglob('*') if p.is_file())
                chunks=response.raw.stream(65536,decode_content=False) if hasattr(response,'raw') else response.iter_content(65536)
                for chunk in chunks:
                    used=self.archive.db.execute('select bytes from traffic where id=1').fetchone()[0]+len(chunk)
                    self.archive.db.execute('update traffic set bytes=? where id=1',(used,));self.archive.db.commit()
                    if used>budget:raise ValueError('Traffic budget exceeded')
                    if disk+len(chunk)>rights.max_disk_bytes or shutil.disk_usage(self.root).free<len(chunk):raise ValueError('Disk budget exceeded')
                    handle.write(chunk);disk+=len(chunk)
            raw=part.read_bytes();decode_payload(raw)
            if len(raw)!=offset+length:raise ValueError('Incomplete payload; preserve partial for resume')
            digest=sha(raw);final=self.root/'sha256'/digest[:2]/(digest+'.msgpack.gz');final.parent.mkdir(parents=True,exist_ok=True)
            if final.exists():
                if sha(final.read_bytes())!=digest:raise ValueError('CAS corruption')
                part.unlink()
            else:part.replace(final)
            item=dict(id=key,url=url,path=str(final),sha256=digest,bytes=len(raw),downloaded_at=stamp(),agreement=asdict(rights))
            self.archive.put('blobs',key,item);self.archive.log(key,'downloaded',digest);return item
        except Exception as exc:
            if not isinstance(exc,PermissionError):self.archive.log(key,'error',type(exc).__name__)
            raise
        finally:
            if 'response' in locals():response.close()


def orient_score(payload,owner):
    """Use per-round stable SteamID membership, never title order or score text."""
    errors=[];counts=Counter();rounds=payload.get('rounds',[]);teams=set(owner.values());groups={'economy':True,'kills':True,'damage':True,'positions':True}
    if len(teams)!=2 or len(owner)!=10 or not all(isinstance(p,str) and re.fullmatch(r'765\d{14}',p) for p in owner):errors.append('roster_identity')
    if [r.get('round_number') for r in rounds]!=list(range(1,len(rounds)+1)):errors.append('round_sequence')
    last=-1;first_sides=None;ot_sides=None
    def terminal(values):
        hi,lo=sorted(values,reverse=True)
        return (hi==13 and lo<=11) or (hi>=16 and (hi-16)%3==0 and hi-4<=lo<=hi-2)
    def side(p):
        return p.get('team_num') if p.get('team_num') is not None else {'T':2,'TERRORIST':2,'CT':3,'COUNTER-TERRORIST':3}.get(str(p.get('side','')).upper())
    for index,r in enumerate(rounds):
        participants=r.get('start_players',[]);sides={2:set(),3:set()}
        ids=[p.get('steamid') for p in participants]
        if len(ids)!=10 or len(set(ids))!=10 or set(ids)!=set(owner):errors.append('steamids')
        for p in participants:
            if side(p) in sides:sides[side(p)].add(owner.get(p.get('steamid')))
        if any(len(v)!=1 or None in v for v in sides.values()) or sides[2]==sides[3]:errors.append('sides')
        if any(sum(side(p)==which for p in participants)!=5 for which in (2,3)):errors.append('sides')
        if first_sides is None:first_sides={k:set(v) for k,v in sides.items()}
        if index<24:
            phase=index//12;expected=first_sides[2 if phase%2==0 else 3]
        else:
            # The first OT half can start on either side; anchor it to observed
            # SteamID membership, then require MR3 side transitions thereafter.
            if ot_sides is None:ot_sides={k:set(v) for k,v in sides.items()}
            phase=(index-24)//3;expected=ot_sides[2 if phase%2==0 else 3]
        if sides[2]!=expected:errors.append('side_sequence')
        winner=r.get('winner_team_num');team=next(iter(sides[winner])) if winner in sides and len(sides[winner])==1 else None
        if team not in teams:errors.append('winner')
        else:counts[team]+=1
        if len(teams)==2 and index<len(rounds)-1 and terminal([counts[t] for t in teams]):errors.append('early_terminal')
        try:
            # rlin official end_tick is also the next round's start_tick.
            if not last<=r['start_tick']<=r['freeze_end_tick']<r['end_tick']:errors.append('ticks')
            last=r['end_tick']
        except (KeyError,TypeError):errors.append('ticks')
        for name,key in [('kills','kill_feed'),('damage','damage_events')]:
            groups[name]&=key in r
            events=r.get(key,[]);serialized=[encoded(e) for e in events]
            if len(set(serialized))!=len(serialized):errors.append('duplicate_'+name)
            for e in events:
                if 'tick' in e and not r.get('start_tick',0)<=e['tick']<=r.get('end_tick',-1):errors.append('event_ticks')
                for k,v in e.items():
                    if 'steamid' in k.lower().replace('_','') and v not in (None,'0','') and str(v) not in owner:errors.append('event_steamid')
        groups['positions']&='packed_players' in r
        groups['economy']&=all(type(r.get(k)) in (int,float) and 0<=r[k]<1e9 for k in ('ct_equip_value','t_equip_value'))
    score={t:counts[t] for t in sorted(teams)}
    if len(score)==2:
        hi,lo=sorted(score.values(),reverse=True)
        if not ((hi==13 and lo<=11) or (hi>=16 and (hi-16)%3==0 and hi-4<=lo<=hi-2)):errors.append('terminal_score')
    return dict(score=score,winner=max(score,key=score.get) if score and len(set(score.values()))>1 else None,
                steamids=sorted(owner),map_name=payload.get('map'),round_count=len(rounds),
                event_qc_passed=bool(rounds) and not errors,errors=sorted(set(errors)),groups=groups,
                independent_verified=False,ml_ready=False,rules_version=QC_VERSION)


def match_series(source,candidates):
    evidence=[]
    for c in candidates:
        checks={k:bool(source.get(k)) and source.get(k)==c.get(k) for k in ('tournament_id','best_of','score','stage')}
        checks['teams']=len(set(source.get('team_ids',[])))==2 and set(source.get('team_ids',[]))==set(c.get('team_ids',[]))
        try:checks['time']=abs((instant(source['start'])-instant(c['start'])).total_seconds())<=3600
        except (ValueError,KeyError,TypeError):checks['time']=False
        checks['match_namespace']=str(c.get('id','')).startswith('pandascore:') and not str(c.get('id','')).startswith('pandascore:game:')
        evidence.append(dict(target=c.get('id'),checks=checks,confidence=sum(bool(v) for v in checks.values())/len(checks)))
    passed=[r for r in evidence if all(r['checks'].values())]
    return dict(status='candidate' if len(passed)==1 else 'needs_review',target=passed[0]['target'] if len(passed)==1 else None,evidence=evidence,rules_version=VERSION)


def match_map(actual,candidates,evidence):
    eligible=[]
    for c in candidates:
        if actual.get('match_id') and actual['match_id']==c.get('match_id') and all(actual.get(k) and actual.get(k)==c.get(k) for k in ('map_number','map_name','score','winner')) and set(actual.get('steamids',[]))==set(c.get('steamids',[])) and len(set(actual.get('steamids',[])))==10 and str(c.get('id','')).startswith('pandascore:game:'):eligible.append(c)
    origins={e.get('origin') for e in evidence if e.get('reference') and e.get('reviewer')}
    independent='rlin' in origins and bool(origins-{'rlin',None,''})
    return dict(status='confirmed' if len(eligible)==1 and independent else 'needs_review',target=eligible[0]['id'] if len(eligible)==1 and independent else None,evidence=evidence,rules_version=VERSION)


def point_in_time(record,target_series,prediction_time):
    target=instant(prediction_time)
    correct=record.get('series_id')!=target_series and bool(record.get('ended_at')) and instant(record['ended_at'])<target
    published=record.get('published_at')
    return dict(event_time_correct=bool(correct),availability_verified=bool(correct and published and instant(record['ended_at'])<=instant(published)<target))


def admission(m):
    """Structural eligibility is distinct from verified historical availability."""
    required=('downloaded','parsed','event_qc_passed','series_matched','map_matched','independent_verified','tier_verified')
    q=m.get('qc',{});v=m.get('verification',{});digest=m.get('raw_sha256')
    hashes=bool(digest) and digest==m.get('parse_manifest',{}).get('raw_sha256')==q.get('raw_sha256')
    verified=(v.get('score')==q.get('score') and v.get('map_name')==m.get('mapName')==q.get('map_name')
              and v.get('map_number')==m.get('mapNumber') and set(v.get('steamids',[]))==set(q.get('steamids',[]))
              and len(set(v.get('steamids',[])))==10 and q.get('round_count')==sum(v.get('score',{}).values()))
    groups=all(q.get('groups',{}).get(g) for g in ('economy','kills','damage'))
    available=False;ended=False
    try:
        end=instant(v['ended_at']);ended=True
        if m.get('published_at') and m.get('publication_evidence'):available=instant(m['published_at'])>=end
    except (KeyError,TypeError,ValueError):pass
    ready=all(m.get(k) is True for k in required) and m.get('tier') in ('Tier 1','Tier 2','Tier 3') and hashes and verified and groups and ended
    return dict(ml_ready=ready,availability_verified=available,strict_historical_ready=bool(ready and available))
