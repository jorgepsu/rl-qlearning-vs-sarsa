# Coeus Instructions

## Login

```
ssh -A -i ~/.ssh/id_ed25519_psu jorgep@login1.coeus.rc.pdx.edu
```

## Run Sweep

```
bash cluster/submit.sh --map knife_edge --algorithm sarsa --episodes 5000
```

## Check Status of Running Jobs

```
squeue -u "$USER"
```

## Fetch Results
```
bash cluster/fetch.sh                 # all maps
bash cluster/fetch.sh jagged_cliff    # one map
```