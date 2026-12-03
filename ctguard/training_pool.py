"""Read-only reference-manifest loader; no embedding, model, or GT construction."""
from pathlib import Path
from .utils import read_json,read_episodes,fingerprint
from .supervision_loader import PropagationSidecarIndex


def load_training_pool(manifest_path):
    manifest_path=Path(manifest_path)
    manifest=read_json(manifest_path)
    entries=manifest['trajectories']
    cache={}; episodes=[]; owners={}; ids=set(); keys=set()
    excluded=set(manifest['excluded_evaluation_question_ids'])
    for entry in entries:
        if entry['question_id'] in excluded:
            raise ValueError('Evaluation-owned/reserved question cannot enter training pool')
        if entry['episode_id'] in ids or entry['logical_trajectory_key'] in keys:
            raise ValueError('Duplicate episode/trajectory prefix in training manifest')
        file=entry['source_file']
        if file not in cache:cache[file]=read_episodes(file)
        ep=next((e for e in cache[file] if e['episode_id']==entry['episode_id']),None)
        if ep is None or fingerprint(ep)!=entry['original_episode_fingerprint']:
            raise ValueError('Manifest original trajectory missing or changed')
        if ep['question_id']!=entry['question_id'] or ep['split']!='train' or entry['split']!='train':
            raise ValueError('Training question/episode ownership mismatch')
        if len(ep['all_rounds'])-1!=entry['observed_communication_rounds'] or ep['edge_density']!=entry['density']:
            raise ValueError('Observed horizon/density mismatch')
        if ep['question_id'] in owners and owners[ep['question_id']]!=ep['split']:
            raise ValueError('Same question densities cross splits')
        owners[ep['question_id']]=ep['split']; ids.add(ep['episode_id']); keys.add(entry['logical_trajectory_key']); episodes.append(ep)
    sidecar=Path(manifest['supervision_sidecar_file'])
    if not sidecar.is_absolute():sidecar=manifest_path.parent/sidecar
    index=PropagationSidecarIndex(episodes,manifest_path.parent,sidecar)
    for ep in episodes:
        for t in range(1,len(ep['all_rounds'])):
            for a in range(ep['num_agents']):index.target(ep,t,a)
    return episodes,index,manifest
