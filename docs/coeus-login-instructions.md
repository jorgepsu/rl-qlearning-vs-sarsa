# Coeus Instructions

## Login

```
ssh -A -i ~/.ssh/id_ed25519_psu jorgep@login1.coeus.rc.pdx.edu
```

## Run Sweep

```
bash cluster/submit.sh --map jagged_cliff12
```

## Run Multiple Maps

```
for map in gym_cliff jagged_cliff12 jagged_both12 knife_edge12; do
  bash cluster/submit.sh --map "$map"
done
```

## Check Status of Running Jobs

```
squeue -u "$USER"
```

## Fetch Results
```
bash cluster/fetch.sh                 # all maps
bash cluster/fetch.sh jagged_cliff12  # one map
```
