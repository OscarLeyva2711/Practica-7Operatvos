#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <pthread.h>
#include <time.h>

#define NUM_FEATURES   160
#define COL_TOTAL      162
#define LABEL_COL      161
#define MAX_TRN        20000
#define MAX_TST        6000
#define MAX_THREADS    3

static const int K_VALUES[] = {1, 3, 5, 7, 9, 11, 13, 15, 17};
#define NUM_K (int)(sizeof(K_VALUES) / sizeof(K_VALUES[0]))

typedef struct {
    double features[NUM_FEATURES];
    int    label;
} Sample;

typedef struct {
    int    thread_id;
    int    num_threads;
    int    k;
    Sample *trn;
    int     trn_size;
    Sample *tst;
    int     tst_size;
    int     correct;
} ThreadArg;

static Sample trn_data[MAX_TRN];
static Sample tst_data[MAX_TST];
static int    trn_size = 0;
static int    tst_size = 0;

int load_csv(const char *path, Sample *data, int max_rows)
{
    FILE *f = fopen(path, "r");
    if (!f) { perror(path); exit(EXIT_FAILURE); }
    char line[32768];
    int  count = 0;
    while (fgets(line, sizeof(line), f) && count < max_rows) {
        line[strcspn(line, "\r\n")] = '\0';
        if (line[0] == '\0') continue;
        char *tok = strtok(line, ",");
        int   col = 0;
        double vals[COL_TOTAL];
        while (tok && col < COL_TOTAL) { vals[col++] = atof(tok); tok = strtok(NULL, ","); }
        if (col < COL_TOTAL) continue;
        for (int j = 0; j < NUM_FEATURES; j++) data[count].features[j] = vals[j];
        data[count].label = (int)vals[LABEL_COL];
        count++;
    }
    fclose(f);
    return count;
}

static inline double euclidean(const double *a, const double *b)
{
    double s = 0.0;
    for (int i = 0; i < NUM_FEATURES; i++) { double d = a[i]-b[i]; s += d*d; }
    return s;
}

int knn_classify(const Sample *trn, int trn_size, const double *query, int k)
{
    double *best_dist  = malloc(k * sizeof(double));
    int    *best_label = malloc(k * sizeof(int));
    int     found = 0;
    for (int i = 0; i < trn_size; i++) {
        double d = euclidean(trn[i].features, query);
        if (found < k) {
            best_dist[found] = d; best_label[found] = trn[i].label; found++;
            for (int a = found-1; a > 0 && best_dist[a] < best_dist[a-1]; a--) {
                double td = best_dist[a]; best_dist[a] = best_dist[a-1]; best_dist[a-1] = td;
                int tl = best_label[a]; best_label[a] = best_label[a-1]; best_label[a-1] = tl;
            }
        } else if (d < best_dist[k-1]) {
            best_dist[k-1] = d; best_label[k-1] = trn[i].label;
            for (int a = k-1; a > 0 && best_dist[a] < best_dist[a-1]; a--) {
                double td = best_dist[a]; best_dist[a] = best_dist[a-1]; best_dist[a-1] = td;
                int tl = best_label[a]; best_label[a] = best_label[a-1]; best_label[a-1] = tl;
            }
        }
    }
    int max_label = 0;
    for (int i = 0; i < k; i++) if (best_label[i] > max_label) max_label = best_label[i];
    int *votes = calloc(max_label + 1, sizeof(int));
    for (int i = 0; i < k; i++) votes[best_label[i]]++;
    int pred = 0, max_v = -1;
    for (int l = 1; l <= max_label; l++) if (votes[l] > max_v) { max_v = votes[l]; pred = l; }
    free(best_dist); free(best_label); free(votes);
    return pred;
}

void *thread_func(void *arg)
{
    ThreadArg *a = (ThreadArg *)arg;
    int correct = 0;
    for (int i = a->thread_id; i < a->tst_size; i += a->num_threads) {
        int pred = knn_classify(a->trn, a->trn_size, a->tst[i].features, a->k);
        if (pred == a->tst[i].label) correct++;
    }
    a->correct = correct;
    return NULL;
}

double run_knn(int k, int n_threads, double *accuracy_out)
{
    pthread_t  tids[MAX_THREADS];
    ThreadArg  args[MAX_THREADS];
    struct timespec t0, t1;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    for (int t = 0; t < n_threads; t++) {
        args[t].thread_id = t; args[t].num_threads = n_threads; args[t].k = k;
        args[t].trn = trn_data; args[t].trn_size = trn_size;
        args[t].tst = tst_data; args[t].tst_size = tst_size;
        args[t].correct = 0;
        pthread_create(&tids[t], NULL, thread_func, &args[t]);
    }
    int total_correct = 0;
    for (int t = 0; t < n_threads; t++) { pthread_join(tids[t], NULL); total_correct += args[t].correct; }
    clock_gettime(CLOCK_MONOTONIC, &t1);
    double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) / 1e9;
    *accuracy_out = (double)total_correct / tst_size * 100.0;
    return elapsed;
}

int main(int argc, char *argv[])
{
    if (argc < 3) { fprintf(stderr, "Uso: %s <trn_set.csv> <tst_set.csv>\n", argv[0]); return EXIT_FAILURE; }

    printf("Cargando datos de entrenamiento...\n");
    trn_size = load_csv(argv[1], trn_data, MAX_TRN);
    printf("  %d muestras cargadas.\n", trn_size);

    printf("Cargando datos de prueba...\n");
    tst_size = load_csv(argv[2], tst_data, MAX_TST);
    printf("  %d muestras cargadas.\n\n", tst_size);

    printf("%-6s  %-14s  %-12s  %-14s  %-12s  %-14s  %-12s\n",
           "k",
           "T1 Tiempo(s)", "T1 Exact(%)",
           "T2 Tiempo(s)", "T2 Exact(%)",
           "T3 Tiempo(s)", "T3 Exact(%)");
    printf("%-6s  %-14s  %-12s  %-14s  %-12s  %-14s  %-12s\n",
           "------",
           "--------------", "------------",
           "--------------", "------------",
           "--------------", "------------");

    for (int ki = 0; ki < NUM_K; ki++) {
        int k = K_VALUES[ki];
        double acc[3], elapsed[3];
        for (int nt = 1; nt <= MAX_THREADS; nt++)
            elapsed[nt-1] = run_knn(k, nt, &acc[nt-1]);

        printf("%-6d  %-14.4f  %-12.4f  %-14.4f  %-12.4f  %-14.4f  %-12.4f\n",
               k,
               elapsed[0], acc[0],
               elapsed[1], acc[1],
               elapsed[2], acc[2]);
    }

    printf("\nListo.\n");
    return EXIT_SUCCESS;
}