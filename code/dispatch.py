"""Priority dispatch queue variants. Requests arrive with an urgency; the most urgent is served first."""
import heapq, bisect


class HeapQueue:
    name = "binary heap"
    def __init__(self): self.h = []
    def push(self, u, x): heapq.heappush(self.h, (-u, x))
    def pop(self): return heapq.heappop(self.h)


class SortedListQueue:
    name = "sorted list (insort)"
    def __init__(self): self.a = []
    def push(self, u, x): bisect.insort(self.a, (u, x))
    def pop(self): return self.a.pop()


class ResortQueue:
    name = "unsorted list + max scan"
    def __init__(self): self.a = []
    def push(self, u, x): self.a.append((u, x))
    def pop(self):
        i = max(range(len(self.a)), key=self.a.__getitem__)
        self.a[i], self.a[-1] = self.a[-1], self.a[i]
        return self.a.pop()
