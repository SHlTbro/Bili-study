# 0002. Consolidate Five Stores on VM and Retire MongoDB & Host Docker Desktop

We consolidate all five persistent stores (MySQL 8, Milvus 2.5 + Attu, MinIO, Neo4j, Redis 7) onto the CentOS 7 VM (`192.168.85.101`) and remove MongoDB (`motor`/event-stream sidecar) and host Docker Desktop. Host Windows has `hypervisorlaunchtype=Off`, which physically prevents Docker Desktop from running alongside VMware, while MongoDB was unused by core video learning, RAG, or tutoring flows.

## Considered Options
- Enable Hyper-V for Docker Desktop on host: rejected because it conflicts with the existing VMware VM hosting Milvus and Neo4j.
- Keep MongoDB for `learning_event`: rejected to cut VM memory overhead below 5.5 GB RSS and remove an idle dependency.

## Consequences
- `GET /health/ready` checks only the five active stores: MySQL, Milvus, MinIO, Neo4j, and Redis.
- Legacy host MySQL `edu` and Milvus collections remain untouched as cold backups; v2 uses the clean `bili_study_v2` schema.
