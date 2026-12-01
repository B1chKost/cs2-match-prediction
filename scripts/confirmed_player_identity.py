"""Evidence-only identity repair for new research datasets."""
from cs2_predictor.map_data import HISTORY_ID_REPAIRS


def confirmed_team_map(mappings, audit):
    result={key:row['canonical'] for key,row in mappings.items() if row.get('canonical') and not row.get('conflict')}
    for key,row in audit.items():
        if row.get('accepted') is not True:
            continue
        if key not in HISTORY_ID_REPAIRS or row.get('canonical')!=HISTORY_ID_REPAIRS[key][2] or len(row.get('evidence',[]))<2:
            raise ValueError('Unproved or unrecognized identity repair: '+key)
        old=mappings.get(key,{})
        if old.get('conflict') or (old.get('canonical') and old['canonical']!=row['canonical']):
            raise ValueError('Conflicting reviewed identity: '+key)
        result[key]=row['canonical']
    return result
