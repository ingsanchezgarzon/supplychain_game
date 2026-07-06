# data_logs/ — contrato con 02_analyze

Este directorio es el punto de lectura determinista para el paso `02_analyze`
de este dominio. El simulador ya escribe su output real en: **docs/ (no run logs yet)**

Pendiente de estandarizar: apuntar (symlink o export explícito) esos outputs
existentes hacia este `data_logs/` con un esquema fijo (mismo set de columnas/
campos JSON en cada corrida), para que el motor NES (`core_engine/nes/`) los
consuma sin parsing ad-hoc. Ver `docs/NES_ENGINE.md` — Principio de determinismo.
