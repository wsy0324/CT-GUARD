"""Resume the frozen paired CV, preserving finished models and original audit."""
from pathlib import Path
import csv
import shutil

ROOT = Path(__file__).resolve().parents[1]
source = (ROOT / 'scripts/expanded_pool_paired_cv.py').read_text(encoding='utf-8')
start = source.index("    if list(OUT.glob(")
end = source.index("    eps,index,manifest=", start)
source = source[:start] + "    before=read_json(OUT/'protected_snapshot_before.json')\n    assert all(Path(p).exists() and helper.smoke.sha(Path(p))==h for p,h in before.items()), 'Protected input changed'\n" + source[end:]
start = source.index('    plans=freeze(entries,index)')
end = source.index('    for f in plans:', start)
source = source[:start] + "    plans=read_json(OUT/'fold_manifest.json')['folds']\n    assert plans==freeze(entries,index)\n    foldsha=helper.smoke.sha(OUT/'fold_manifest.json')\n    assert (OUT/'fold_manifest.sha256').read_text().strip()==foldsha\n" + source[end:]
source = source.replace("    shutil.copyfile(ROOT/'outputs/expanded_training_pool/episodes.jsonl',OUT/'episodes.jsonl')", "    assert helper.smoke.sha(ROOT/'outputs/expanded_training_pool/episodes.jsonl')==helper.smoke.sha(OUT/'episodes.jsonl')")
source = source.replace("    shutil.copyfile(ROOT/'outputs/expanded_training_pool/supervision_sidecars.jsonl',OUT/'supervision_sidecars.jsonl')", "    assert helper.smoke.sha(ROOT/'outputs/expanded_training_pool/supervision_sidecars.jsonl')==helper.smoke.sha(OUT/'supervision_sidecars.jsonl')")
source = source.replace("    write_json(OUT/'config.json',cfg)", "    assert read_json(OUT/'config.json')==cfg")
source = source.replace('    helper.smoke.encode_real(config,eps)', "    assert read_json(OUT/'embedding_metadata.json')['raw_episodes_sha256']==helper.smoke.sha(OUT/'episodes.jsonl')")
source = source.replace("            history=[];start=time.monotonic()\n            for epoch in range(1,51):", """            completed=(folder/'training_verification.json').exists()
            if completed:
                verification=read_json(folder/'training_verification.json')
                assert verification['optimizer_steps']==50 and verification['initial_state_sha256']==initialhashes[-1]
                saved=torch.load(folder/'checkpoint_final.pt',map_location=config.device,weights_only=False)
                assert saved['fold_manifest_sha256']==foldsha and saved['optimizer_steps']==50
                model.load_state_dict(saved['state_dict']);model.eval()
                with (folder/'training_log.csv').open(encoding='utf-8-sig') as stream:
                    history=list(csv.DictReader(stream))
                assert len(history)==50 and int(history[-1]['epoch'])==50
                history=[{k:float(v) if k!='scope' else v for k,v in r.items()} for r in history]
                tm={'f1':history[-1]['training_f1']}
                print(f"REUSE completed fold{f['fold']} model{arm}",flush=True)
            else:
                if (folder/'training_log.csv').exists():
                    backup=folder/'training_log_interrupted.csv'
                    if not backup.exists():shutil.copyfile(folder/'training_log.csv',backup)
                history=[]
            start=time.monotonic()
            for epoch in ([] if completed else range(1,51)):""")
source = source.replace("            torch.save({'state_dict':", "            if not completed:torch.save({'state_dict':")
source = source.replace("            write_csv(folder/'heldout_scores.csv',rows);allrows.extend(rows)", "            if not completed:write_csv(folder/'heldout_scores.csv',rows)\n            allrows.extend(rows)")
source = source.replace("            write_json(folder/'training_verification.json',", "            if not completed:write_json(folder/'training_verification.json',")
source = source.replace('            del model,optimizer,batch,hb,out,logits;', '            del model,optimizer,batch,hb,out;')
exec(compile(source, str(ROOT/'scripts/expanded_pool_paired_cv.py'), 'exec'))
