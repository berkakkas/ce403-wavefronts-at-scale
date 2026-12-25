#pragma once
#include "common.hpp"
#include <omp.h>

// x and y index the first row/column relative to this rank's block.
// top and west contain the incoming borders and are updated in place.
// Different tiles on one wave use disjoint intervals of both arrays.
inline Result tiles(const char* a, const char* b, int h, int w,
                    int row0, int col0, int t, Scores s,
                    int* top, int* west, int* corners) {
    const int nr=1+(h-1)/t, nc=1+(w-1)/t;
    for (int r=0; r<nr; ++r) corners[r]=west[r*t];
    Result total;
    #pragma omp parallel
    {
        Result local;
        for (int d=0; d<nr+nc-1; ++d) {
            const int first=std::max(0,d-nc+1), last=std::min(d,nr-1);
            #pragma omp for schedule(static)
            for (int r=first; r<=last; ++r) {
                const int x=r*t, y=(d-r)*t;
                const int end_i=x+std::min(t,h-x), end_j=y+std::min(t,w-y);
                int corner=corners[r];
                // Save the old NE corner for the next tile to the right.
                corners[r]=top[end_j];
                for (int i=x+1; i<=end_i; ++i) {
                    int nw=corner, left=west[i];
                    corner=left;
                    for (int j=y+1; j<=end_j; ++j) {
                        const int up=top[j];
                        left=cell(nw,up,left,a[i],b[j],s);
                        nw=up;
                        top[j]=left;
                        local.add(left,row0+i,col0+j);
                    }
                    west[i]=left;
                }
            } // implicit barrier before consuming bottom/right borders
        }
        #pragma omp critical
        total.merge(local);
    }
    return total;
}

// Optional pipeline boundary. With no boundary, both zero columns stay zero.
inline Result rows(const char* a, const char* b, int h, int w, int row0, int col0,
                   Scores s, int*& prev, int*& curr, int* border=nullptr) {
    Result out;
    if (border) {
        prev[0]=border[0];
        border[0]=prev[w];
    }
    for (int i=1; i<=h; ++i) {
        curr[0]=border ? border[i]:0;
        for (int j=1; j<=w; ++j) {
            int v=cell(prev[j-1],prev[j],curr[j-1],a[i],b[j],s);
            curr[j]=v;
            out.sum+=uint32_t(v);
            // Traversal is row-major, so the first occurrence wins ties.
            if (v>out.best) {out.best=v; out.i=row0+i; out.j=col0+j;}
        }
        if (border) border[i]=curr[w];
        std::swap(prev,curr);
    }
    return out;
}
