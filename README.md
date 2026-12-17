# Задача Дирихле в области-сапожке

Вариант 8 задания по СКМиТ. Разностная схема для уравнения Пуассона
решается методом сопряжённых градиентов с диагональным
предобуславливанием. Доступны последовательная, OpenMP, MPI, MPI+OpenMP
и MPI+CUDA реализации.

## Сборка на IBM Polus

Из PowerShell загрузите исходники в отдельный каталог на Polus.

```powershell
ssh polus "mkdir -p skipodi-mpi-cuda"
scp Makefile problem.h profile.h domain.h poisson.cpp poisson_mpi.cpp poisson_cuda.cu cuda_checks.sh cuda_bench.lsf polus:skipodi-mpi-cuda/
ssh polus
```

На узле входа загрузите Spectrum MPI и проверьте, что `nvcc` доступен в
`PATH`. Если компилятор отсутствует, используйте `module avail cuda`,
чтобы найти установленный модуль.

```bash
cd ~/skipodi-mpi-cuda
module load SpectrumMPI
export OMPI_CC=gcc
export OMPI_CXX=g++
nvcc --version
make cpu
make poisson_cuda ARCH=sm_60 HOST_COMP=mpicc
```

Для Tesla P100 используется `sm_60`. Для `sm_35` нужен CUDA Toolkit с
поддержкой этой архитектуры. Ключи `ARCH` и `HOST_COMP` передаются
непосредственно `nvcc`.
[Оборудование Polus](https://hpc.cs.msu.ru/polus)

## Контроль на одном и двух GPU

В каталоге сборки подайте одну задачу LSF. Все расчёты выполняются на
вычислительном узле.

```bash
bsub -gpu "num=2:mode=exclusive_process" < cuda_checks.sh
bjobs -a -w
```

Если LSF на узле использует старый синтаксис запроса GPU, эквивалентная
подача выглядит так.

```bash
bsub -R "span[hosts=1] rusage[ngpus_excl_p=2]" < cuda_checks.sh
```

Дождитесь `DONE` и проверьте `cuda-checks.<JobID>.out` и `.err`. В
`.out` ожидаются девять строк результатов и `MPI+CUDA checks passed`.
На сетке 80×80 ожидаются 185 итераций, `normE=1.1211019361` и
`normC=0.9999903838` с допуском для норм `5e-9`.
[Резервирование GPU в LSF](https://www.ibm.com/docs/en/spectrum-lsf/10.1.0?topic=jobs-submitting-that-require-gpu-resources)

## Замеры и итоговый отчёт

Перед серией подберите размеры сетки и предел итераций пробным запуском.
По умолчанию используется сетка 18000×18000 и 10 итераций. Массива для
одного GPU требуется около 14.5 GiB. Фактические доступная и выделенная
память печатаются в строке `device_rank=`. Сравнивайте CPU и GPU на одной
и той же сетке и с одинаковым числом итераций. Для второй сетки повторите
обе задачи с новыми `POISSON_GRID_M` и `POISSON_GRID_N`.

Правила настройки пробного запуска и отделения итоговых журналов описаны
в [инструкции Polus](ARCHITECTURE.md#замеры-mpicuda). По умолчанию
каждый режим повторяется трижды.

```bash
POISSON_BENCH_GROUP=cpu bsub < cuda_bench.lsf
POISSON_BENCH_GROUP=gpu bsub -gpu "num=2:mode=exclusive_process" < cuda_bench.lsf
```

Скачайте журналы завершённых задач и передайте их `cuda_tables.py`.
Для графиков нужен Matplotlib.

```text
python -X utf8 cuda_tables.py cuda-bench.111.out cuda-bench.112.out
```

Замените `111` и `112` фактическими Job ID и добавьте журналы других сеток.
Скрипт сохраняет все замеры в `mpi_cuda_runs.csv`, минимумы и фазовые
времена в `mpi_cuda_best.csv`, графики в `mpi_cuda_speedup.png` и таблицы
LaTeX в `cuda_results.tex`. CSV [всех 36 замеров](mpi-cuda-1653351/mpi_cuda_runs.csv)
и [сводка по минимумам](mpi-cuda-1653351/mpi_cuda_best.csv) относятся к
итоговой серии от 10 декабря 2026 года.

[Итоговый отчёт MPI+CUDA](report_mpi_cuda.pdf) включает результаты этапов
1–3, проверку на одном и двух GPU и измерения на двух больших сетках.
Фазовые таблицы отчёта содержат все 36 запусков с полным временем,
временами вычислений, передач и обменов для каждого повтора.
[Исходник отчёта](report_mpi_cuda.tex) собирается из корня проекта в pdfLaTeX
и использует `cuda_results.tex` и `mpi_cuda_speedup.png` из той же папки.
Отдельно доступен [отчёт этапа 3](report_stage3.pdf).
