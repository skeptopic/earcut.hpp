#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <utility>
#include <vector>

namespace mapbox {

namespace util {

template <std::size_t I, typename T>
struct nth {
    inline static typename std::tuple_element<I, T>::type get(const T& t) { return std::get<I>(t); };
};

} // namespace util

namespace detail {

template <typename N = uint32_t>
class Earcut {
public:
    std::vector<N> indices;
    std::size_t vertices = 0;

    template <typename Polygon>
    void operator()(const Polygon& points);

private:
    struct Node {
        Node(N index, double x_, double y_) : x(x_), y(y_), i(index), steiner(0) {}
        Node(const Node&) = delete;
        Node& operator=(const Node&) = delete;
        Node(Node&&) = delete;
        Node& operator=(Node&&) = delete;

        const double x;
        const double y;

        // previous and next vertice nodes in a polygon ring
        Node* prev = nullptr;
        Node* next = nullptr;

        // z-order curve value
        int32_t z = 0;

        // original index in polygon
        const N i : (sizeof(N) * 8 - 1);

        // indicates whether this is a steiner point
        N steiner : 1;

        // previous and next nodes in z-order
        Node* prevZ = nullptr;
        Node* nextZ = nullptr;
    };

    template <typename Ring>
    Node* linkedList(const Ring& points, const bool clockwise);
    Node* filterPoints(Node* start, Node* end = nullptr);
    void earcutLinked(Node* ear);
    bool isEar(Node* ear);
    bool isEarHashed(Node* ear);
    Node* cureLocalIntersections(Node* start);
    void splitEarcut(Node* start);
    template <typename Polygon>
    Node* eliminateHoles(const Polygon& points, Node* outerNode);
    static bool compareXYSlope(const Node* a, const Node* b);
    Node* eliminateHole(Node* hole, Node* outerNode);
    void buildBlockIndex(std::size_t maxNodes, std::size_t numHoles);
    void indexSegment(Node* head, Node* stop);
    void growBlock(Node* head, Node* tail);
    Node* liveBlockStop(std::size_t b);
    Node* liveBlockHead(std::size_t b);
    Node* findHoleBridge(Node* hole, Node* outerNode);
    bool sectorContainsSector(const Node* m, const Node* p);
    void indexCurve(Node* start);
    void sortNodes(std::size_t n);
    void radixPass(std::size_t n, Node** src, const uint32_t* srcZ, Node** dst, uint32_t* dstZ, uint32_t shift);
    int32_t zOrder(const double x_, const double y_);
    Node* getLeftmost(Node* start);
    bool pointInTriangle(double ax, double ay, double bx, double by, double cx, double cy, double px, double py) const;
    bool isValidDiagonal(Node* a, Node* b);
    double area(const Node* p, const Node* q, const Node* r) const;
    bool equals(const Node* p1, const Node* p2);
    bool intersects(const Node* p1, const Node* q1, const Node* p2, const Node* q2, bool includeBoundary = true);
    bool onSegment(const Node* p, const Node* q, const Node* r);
    bool intersectsPolygon(const Node* a, const Node* b);
    bool locallyInside(const Node* a, const Node* b);
    bool middleInside(const Node* a, const Node* b);
    Node* splitPolygon(Node* a, Node* b);
    template <typename Point>
    Node* insertNode(std::size_t i, const Point& p, Node* last);
    void removeNode(Node* p);

    bool hashing;

    // set by filterPoints whenever it removes at least one node; read by earcutLinked's stall
    // handler to decide whether another clip pass is worth attempting before the costlier stages
    bool filteredOut = false;

    double minX, maxX;
    double minY, maxY;
    double inv_size = 0;

    template <typename T, typename Alloc = std::allocator<T>>
    class ObjectPool {
    public:
        ObjectPool() { allocateNewBlock(256); }
        ObjectPool(std::size_t blockSize_) : baseBlockSize(blockSize_) {
            allocateNewBlock(std::max<std::size_t>(blockSize_, 256));
        }
        ~ObjectPool() { clear(); }
        template <typename... Args>
        T* construct(Args&&... args) {
            // If current block is full, move to next block or allocate new one
            if (currentIndex >= baseBlockSize) {
                currentBlockIndex++;
                if (currentBlockIndex < memoryBlocks.size()) {
                    // Reuse existing block
                    currentIndex = 0;
                } else {
                    // Allocate a new one
                    allocateNewBlock(baseBlockSize);
                }
            }

            T* object = memoryBlocks[currentBlockIndex].get() + currentIndex;
            alloc_traits::construct(alloc, object, std::forward<Args>(args)...);
            totalObjects++;
            currentIndex++;
            return object;
        }
        void reset() { clear(); }
        void clear() {
            // Destroy all objects, but keep blocks allocated for reuse
            std::size_t objectsDestroyed = 0;
            for (std::size_t blockIdx = 0; blockIdx < memoryBlocks.size() && objectsDestroyed < totalObjects;
                 ++blockIdx) {
                // check if we are in the last block
                std::size_t objectsInThisBlock = std::min(baseBlockSize, totalObjects - objectsDestroyed);
                for (std::size_t i = 0; i < objectsInThisBlock; ++i) {
                    T* object = memoryBlocks[blockIdx].get() + i;
                    alloc_traits::destroy(alloc, object);
                }
                objectsDestroyed += objectsInThisBlock;
            }
            // Reset to start from first block again
            currentBlockIndex = 0;
            currentIndex = 0;
            totalObjects = 0;
        }

    private:
        Alloc alloc;
        typedef typename std::allocator_traits<Alloc> alloc_traits;

        // Custom deleter that uses the allocator
        struct AllocDeleter {
            Alloc alloc;
            std::size_t capacity;
            void operator()(T* ptr) { alloc_traits::deallocate(alloc, ptr, capacity); }
        };

        std::vector<std::unique_ptr<T[], AllocDeleter>> memoryBlocks;
        std::vector<std::size_t> blockCapacities;
        std::size_t currentBlockIndex = 0;
        std::size_t currentIndex = 0;
        std::size_t totalObjects = 0;
        std::size_t baseBlockSize = 256;

        void allocateNewBlock(std::size_t capacity) {
            T* rawMemory = alloc_traits::allocate(alloc, capacity);
            auto newBlock = std::unique_ptr<T[], AllocDeleter>(rawMemory, AllocDeleter{alloc, capacity});
            memoryBlocks.push_back(std::move(newBlock));
            blockCapacities.push_back(capacity);
            currentBlockIndex = memoryBlocks.size() - 1;
            currentIndex = 0;
        }
    };

    std::unique_ptr<ObjectPool<Node>> nodes;
    std::vector<Node*> holeQueue;

    // scratch buffers reused across calls and grown on demand: two node-ref arrays that
    // ping-pong during the radix passes, plus parallel z-value arrays so the passes read
    // z from contiguous memory instead of dereferencing each node. 256-entry histogram for
    // 8-bit digits; the small histogram keeps per-call setup cheap (most rings are short)
    std::vector<Node*> sortArr;
    std::vector<Node*> sortBuf;
    std::vector<uint32_t> zArr;
    std::vector<uint32_t> zBuf;
    std::array<uint32_t, 256> counts;

    // Block-bbox index for findHoleBridge (mapbox/earcut#183, ported from
    // https://github.com/mapbox/earcut/commit/526aefd): one [minX,minY,maxX,maxY] bbox per K
    // consecutive ring edges, in a flat array, so the leftward-ray scan can skip whole
    // blocks in O(1) instead of walking the entire merged ring. Grown append-only — the outer
    // ring seeds it, then each merged hole appends a segment (head node, stop node, K-blocks
    // over head..stop); independent segments, not a ring tiling, since splices land mid-ring.
    // Buffers are sized once from the input upper bound and reused across calls.
    //
    // filterPoints only drops collinear/coincident points, so a stale bbox stays a conservative
    // superset of its live edges (never a false skip); the scan skips dead nodes (p->prev->next
    // != p) and lazily advances a dead stop. Blocks are scanned in append (not ring) order, so
    // the chosen bridge can differ from the un-indexed code — a different but equally valid result.
    static constexpr std::size_t K = 16; // edges per block

    std::vector<double> blockBBox; // [minX,minY,maxX,maxY] per block
    std::size_t numBlocks = 0;
    std::vector<Node*> blockHead; // first node of each block's segment
    std::vector<Node*> blockStop; // node just past each block's segment (exclusive walk bound)

    // true only while eliminateHoles merges holes, so removeNode keeps the block index live (growBlock)
    bool indexActive = false;
};

template <typename N>
template <typename Polygon>
void Earcut<N>::operator()(const Polygon& points) {
    // reset
    indices.clear();
    vertices = 0;

    if (points.empty()) return;

    double x;
    double y;
    int threshold = 80;
    std::size_t len = 0;

    for (size_t i = 0; threshold >= 0 && i < points.size(); i++) {
        threshold -= static_cast<int>(points[i].size());
        len += points[i].size();
    }

    // estimate size of nodes and indices
    if (!nodes) {
        std::size_t estimatedNodes = len * 3 / 2;
        nodes = std::make_unique<ObjectPool<Node>>(std::max<std::size_t>(estimatedNodes, 256));
    }
    indices.reserve(len + points[0].size());

    Node* outerNode = linkedList(points[0], true);
    if (!outerNode || outerNode->prev == outerNode->next) return;

    if (points.size() > 1) outerNode = eliminateHoles(points, outerNode);

    // if the shape is not too simple, we'll use z-order curve hash later; calculate polygon bbox
    hashing = threshold < 0;
    if (hashing) {
        Node* p = outerNode->next;
        minX = maxX = outerNode->x;
        minY = maxY = outerNode->y;
        do {
            x = p->x;
            y = p->y;
            minX = std::min<double>(minX, x);
            minY = std::min<double>(minY, y);
            maxX = std::max<double>(maxX, x);
            maxY = std::max<double>(maxY, y);
            p = p->next;
        } while (p != outerNode);

        // minX, minY and inv_size are later used to transform coords into integers for z-order calculation
        inv_size = std::max<double>(maxX - minX, maxY - minY);
        inv_size = inv_size != .0 ? (32767. / inv_size) : .0;
    }

    earcutLinked(outerNode);

    nodes->clear();
    holeQueue.clear();
}

// create a circular doubly linked list from polygon points in the specified winding order
template <typename N>
template <typename Ring>
typename Earcut<N>::Node* Earcut<N>::linkedList(const Ring& points, const bool clockwise) {
    using Point = typename Ring::value_type;
    double sum = 0;
    const std::size_t len = points.size();
    std::size_t i, j;
    Node* last = nullptr;

    // calculate original winding order of a polygon ring
    for (i = 0, j = len > 0 ? len - 1 : 0; i < len; j = i++) {
        const auto& p1 = points[i];
        const auto& p2 = points[j];
        const double p20 = util::nth<0, Point>::get(p2);
        const double p10 = util::nth<0, Point>::get(p1);
        const double p11 = util::nth<1, Point>::get(p1);
        const double p21 = util::nth<1, Point>::get(p2);
        sum += (p20 - p10) * (p11 + p21);
    }

    // link points into circular doubly-linked list in the specified winding order
    if (clockwise == (sum > 0)) {
        for (i = 0; i < len; i++) last = insertNode(vertices + i, points[i], last);
    } else {
        for (i = len; i-- > 0;) last = insertNode(vertices + i, points[i], last);
    }

    if (last && equals(last, last->next)) {
        removeNode(last);
        last = last->next;
    }

    vertices += len;

    return last;
}

// Remove collinear or coincident points; removability depends only on a node's immediate
// neighbors, so we sweep forward and re-check the predecessor after each removal. With no `end`
// we sweep the whole ring, lapping until nothing is removable (the fixpoint the clipper needs).
// With an explicit `end` we heal only the dirty window around a bridge/diagonal cut, stopping at
// `end` rather than lapping — O(window) instead of O(ring).
template <typename N>
typename Earcut<N>::Node* Earcut<N>::filterPoints(Node* start, Node* end) {
    if (!end) end = start;
    const bool full = end == start;

    Node* p = start;
    bool again;
    do {
        again = false;
        if (p != p->next && !p->steiner && (equals(p, p->next) || area(p->prev, p, p->next) == 0)) {
            if (full || p == end) end = p->prev; // pull the stop bound back past the removal
            filteredOut = true;
            removeNode(p);
            p = p->prev; // re-check the predecessor
            again = true;
        } else if (full || p != end) {
            p = p->next;
            again = !full; // local heal: keep looping until the sweep reaches end
        }
    } while (again || p != end);

    return end;
}

// main ear slicing loop which triangulates a polygon (given as a linked list)
template <typename N>
void Earcut<N>::earcutLinked(Node* ear) {
    if (!ear) return;

    // interlink polygon nodes in z-order
    if (hashing) indexCurve(ear);

    Node* stop = ear;
    bool cured = false;

    // iterate through ears, slicing them one by one
    while (ear->prev != ear->next) {
        Node* prev = ear->prev;
        Node* next = ear->next;

        if (area(prev, ear, next) < 0 && (hashing ? isEarHashed(ear) : isEar(ear))) {
            // cut off the triangle
            indices.emplace_back(prev->i);
            indices.emplace_back(ear->i);
            indices.emplace_back(next->i);

            removeNode(ear);
            ear = next;
            stop = next;
            continue;
        }

        ear = next;

        // if we looped through the whole remaining polygon and can't find any more ears
        if (ear == stop) {
            // try filtering collinear/coincident points and slicing again — repeat as long as
            // filtering actually removes nodes, since each removal can expose new ears
            filteredOut = false;
            ear = filterPoints(ear);
            if (filteredOut) {
                stop = ear;
                continue;
            }

            // filtering is exhausted: cure small local self-intersections once, then retry
            if (!cured) {
                ear = cureLocalIntersections(ear);
                stop = ear;
                cured = true;
                continue;
            }

            // as a last resort, try splitting the remaining polygon into two
            splitEarcut(ear);
            break;
        }
    }
}

// check whether a polygon node forms a valid ear with adjacent nodes
template <typename N>
bool Earcut<N>::isEar(Node* ear) {
    // reflex check (area(a, b, c) >= 0) is hoisted into the earcutLinked caller
    const Node* a = ear->prev;
    const Node* b = ear;
    const Node* c = ear->next;
    const double ax = a->x, bx = b->x, cx = c->x, ay = a->y, by = b->y, cy = c->y;

    // triangle bbox
    const double x0 = std::min(ax, std::min(bx, cx));
    const double y0 = std::min(ay, std::min(by, cy));
    const double x1 = std::max(ax, std::max(bx, cx));
    const double y1 = std::max(ay, std::max(by, cy));

    // make sure we don't have other points inside the potential ear
    Node* p = c->next;
    while (p != a) {
        if (p->x >= x0 && p->x <= x1 && p->y >= y0 && p->y <= y1 && !(ax == p->x && ay == p->y) &&
            pointInTriangle(ax, ay, bx, by, cx, cy, p->x, p->y) && area(p->prev, p, p->next) >= 0)
            return false;
        p = p->next;
    }
    return true;
}

template <typename N>
bool Earcut<N>::isEarHashed(Node* ear) {
    // reflex check is hoisted into the earcutLinked caller (see isEar)
    const Node* a = ear->prev;
    const Node* b = ear;
    const Node* c = ear->next;
    const double ax = a->x, bx = b->x, cx = c->x, ay = a->y, by = b->y, cy = c->y;

    // triangle bbox
    const double x0 = std::min(ax, std::min(bx, cx));
    const double y0 = std::min(ay, std::min(by, cy));
    const double x1 = std::max(ax, std::max(bx, cx));
    const double y1 = std::max(ay, std::max(by, cy));

    // z-order range for the current triangle bbox;
    const int32_t minZ = zOrder(x0, y0);
    const int32_t maxZ = zOrder(x1, y1);

    Node* p = ear->prevZ;
    while (p && p->z >= minZ) { // look for points inside the triangle in decreasing z-order
        if (p->x >= x0 && p->x <= x1 && p->y >= y0 && p->y <= y1 && p != c && !(ax == p->x && ay == p->y) &&
            pointInTriangle(ax, ay, bx, by, cx, cy, p->x, p->y) && area(p->prev, p, p->next) >= 0)
            return false;
        p = p->prevZ;
    }
    Node* n = ear->nextZ;
    while (n && n->z <= maxZ) { // look for points in increasing z-order
        if (n->x >= x0 && n->x <= x1 && n->y >= y0 && n->y <= y1 && n != c && !(ax == n->x && ay == n->y) &&
            pointInTriangle(ax, ay, bx, by, cx, cy, n->x, n->y) && area(n->prev, n, n->next) >= 0)
            return false;
        n = n->nextZ;
    }
    return true;
}

// go through all polygon nodes and cure small local self-intersections
template <typename N>
typename Earcut<N>::Node* Earcut<N>::cureLocalIntersections(Node* start) {
    Node* p = start;
    bool cured = false;
    do {
        Node* a = p->prev;
        Node* b = p->next->next;

        if (intersects(a, p, p->next, b, false) && locallyInside(a, b) && locallyInside(b, a)) {
            indices.emplace_back(a->i);
            indices.emplace_back(p->i);
            indices.emplace_back(b->i);

            // remove two nodes involved
            removeNode(p);
            removeNode(p->next);

            p = start = b;
            cured = true;
        }
        p = p->next;
    } while (p != start);

    return cured ? filterPoints(p) : p;
}

// try splitting polygon into two and triangulate them independently
template <typename N>
void Earcut<N>::splitEarcut(Node* start) {
    // look for a valid diagonal that divides the polygon into two
    Node* a = start;
    do {
        Node* b = a->next->next;
        while (b != a->prev) {
            if (a->i != b->i && isValidDiagonal(a, b)) {
                // split the polygon in two by the diagonal
                Node* c = splitPolygon(a, b);

                // filter colinear points around the cuts
                a = filterPoints(a, a->next);
                c = filterPoints(c, c->next);

                // run earcut on each half
                earcutLinked(a);
                earcutLinked(c);
                return;
            }
            b = b->next;
        }
        a = a->next;
    } while (a != start);
}

// link every hole into the outer loop, producing a single-ring polygon without holes
template <typename N>
template <typename Polygon>
typename Earcut<N>::Node* Earcut<N>::eliminateHoles(const Polygon& points, Node* outerNode) {
    const size_t len = points.size();

    holeQueue.clear();
    for (size_t i = 1; i < len; i++) {
        Node* list = linkedList(points[i], false);
        if (list) {
            if (list == list->next) list->steiner = true;
            holeQueue.push_back(getLeftmost(list));
        }
    }
    std::sort(holeQueue.begin(), holeQueue.end(), compareXYSlope);

    // block-bbox index for findHoleBridge, grown append-only as holes merge (see notes
    // above buildBlockIndex). Seed it with the outer ring, then append each merged hole.
    buildBlockIndex(vertices, len - 1);
    indexSegment(outerNode, outerNode);

    // process holes from left to right; indexActive lets removeNode keep block bboxes live as
    // filterPoints heals edges during merges (see growBlock)
    indexActive = true;
    for (size_t i = 0; i < holeQueue.size(); i++) {
        outerNode = eliminateHole(holeQueue[i], outerNode);
    }
    indexActive = false;

    // collapse collinear/coincident points across the whole merged ring once before clipping
    return filterPoints(outerNode);
}

template <typename N>
bool Earcut<N>::compareXYSlope(const Node* a, const Node* b) {
    // when the left-most point of 2 holes meet at a vertex, sort the holes counterclockwise so that when we find
    // the bridge to the outer shell is always the point that they meet at.
    if (a->x != b->x) return a->x < b->x;
    if (a->y != b->y) return a->y < b->y;
    // earcut.js compares the slopes directly; a zero-length edge then yields NaN,
    // which Array#sort tolerates but std::sort must never see (comparators must be
    // a strict weak ordering). Cross-multiply instead — safe since both dx are
    // non-negative for leftmost points — and order zero-length edges first so the
    // ordering stays strict.
    const double adx = a->next->x - a->x, ady = a->next->y - a->y;
    const double bdx = b->next->x - b->x, bdy = b->next->y - b->y;
    const bool aDegenerate = adx == 0 && ady == 0;
    const bool bDegenerate = bdx == 0 && bdy == 0;
    if (aDegenerate != bDegenerate) return aDegenerate;
    return ady * bdx < bdy * adx;
}

// find a bridge between vertices that connects hole with an outer ring and link it
template <typename N>
typename Earcut<N>::Node* Earcut<N>::eliminateHole(Node* hole, Node* outerNode) {
    Node* bridge = findHoleBridge(hole, outerNode);
    if (!bridge) {
        return outerNode;
    }

    Node* bridgeReverse = splitPolygon(bridge, hole);

    // index the merged-in segment before filtering: in ring order the splice runs
    // bridge -> hole -> bridgeReverse -> bridge2 -> (bridge's old next), covering the
    // hole's edges and both new slit edges. filterPoints below only drops collinear /
    // coincident points, so these bboxes stay valid (conservative) supersets.
    Node* bridge2 = bridgeReverse->next;
    indexSegment(bridge, bridge2->next);

    // heal collinear/coincident points around the two new slit edges
    filterPoints(bridgeReverse, bridgeReverse->next);
    return filterPoints(bridge, bridge->next);
}

template <typename N>
void Earcut<N>::buildBlockIndex(std::size_t maxNodes, std::size_t numHoles) {
    // upper bound: every input node indexed once, +2 bridge nodes per hole, plus a partial
    // trailing block per appended segment (outer ring + one per hole)
    const std::size_t maxBlocks = (maxNodes + 2 * numHoles + K - 1) / K + numHoles + 2;
    if (blockBBox.size() < maxBlocks * 4) {
        blockBBox.resize(maxBlocks * 4);
        blockHead.resize(maxBlocks);
        blockStop.resize(maxBlocks);
    }
    numBlocks = 0;
}

// index the ring run head..stop (exclusive) as ceil(len / K) blocks; head == stop means
// the whole ring. each block's bbox covers both endpoints of every edge it owns.
template <typename N>
void Earcut<N>::indexSegment(Node* head, Node* stop) {
    Node* p = head;
    do {
        const std::size_t b = numBlocks++;
        blockHead[b] = p;
        double bMinX = p->x, bMinY = p->y, bMaxX = p->x, bMaxY = p->y;
        std::size_t k = 0;
        do {
            Node* c = p->next;              // edge p->c; bbox must bound both endpoints
            p->z = static_cast<int32_t>(b); // reuse z as the owning block during eliminateHoles (see growBlock)
            if (p->x < bMinX) bMinX = p->x;
            if (p->x > bMaxX) bMaxX = p->x;
            if (p->y < bMinY) bMinY = p->y;
            if (p->y > bMaxY) bMaxY = p->y;
            if (c->x < bMinX) bMinX = c->x;
            if (c->x > bMaxX) bMaxX = c->x;
            if (c->y < bMinY) bMinY = c->y;
            if (c->y > bMaxY) bMaxY = c->y;
            p = c;
        } while (++k < K && p != stop);
        blockStop[b] = p;
        const std::size_t g = b * 4;
        blockBBox[g] = bMinX;
        blockBBox[g + 1] = bMinY;
        blockBBox[g + 2] = bMaxX;
        blockBBox[g + 3] = bMaxY;
    } while (p != stop);
}

// when filterPoints heals an edge head->tail (removing the collinear node between them), the
// healed edge can extend past head's frozen block bbox if its old far endpoint lived in another
// block; grow head's block bbox to cover tail so the leftward-ray prune can't false-skip it.
template <typename N>
void Earcut<N>::growBlock(Node* head, Node* tail) {
    const std::size_t g = static_cast<std::size_t>(head->z) * 4;
    if (tail->x < blockBBox[g]) blockBBox[g] = tail->x;
    if (tail->y < blockBBox[g + 1]) blockBBox[g + 1] = tail->y;
    if (tail->x > blockBBox[g + 2]) blockBBox[g + 2] = tail->x;
    if (tail->y > blockBBox[g + 3]) blockBBox[g + 3] = tail->y;
}

// a removed node keeps its next pointer, and each hop lands on a node that was
// removed later or is still live, so the walk always reaches the live ring
template <typename N>
typename Earcut<N>::Node* Earcut<N>::liveBlockStop(std::size_t b) {
    Node* stop = blockStop[b];
    while (stop->prev->next != stop) stop = stop->next;
    blockStop[b] = stop;
    return stop;
}

// the block's head node can be removed by filterPoints during merges; advance it to the next
// live node so the walk doesn't start on (and immediately terminate at) a dead node. For the
// single full-ring seed block (head == stop) the same forward advance keeps them equal, so the
// do-while still laps the whole ring instead of collapsing to an empty walk.
template <typename N>
typename Earcut<N>::Node* Earcut<N>::liveBlockHead(std::size_t b) {
    Node* head = blockHead[b];
    while (head->prev->next != head) head = head->next;
    blockHead[b] = head;
    return head;
}

// David Eberly's algorithm for finding a bridge between hole and outer polygon
template <typename N>
typename Earcut<N>::Node* Earcut<N>::findHoleBridge(Node* hole, Node* outerNode) {
    Node* p = outerNode;
    const double hx = hole->x;
    const double hy = hole->y;
    double qx = -std::numeric_limits<double>::max();
    Node* m = nullptr;

    // find a segment intersected by a ray from the hole's leftmost point to the left;
    // segment's endpoint with lesser x will be potential connection point
    // unless they intersect at a vertex, then choose the vertex
    if (equals(hole, p)) return p;

    // scan blocks; skip any whose bbox can't hold a crossing that beats qx and lies left
    // of hx (the prune Morton order can't express — explicit per-axis [minY,maxY]/[minX,maxX])
    for (std::size_t b = 0, g = 0; b < numBlocks; b++, g += 4) {
        if (hy < blockBBox[g + 1] || hy > blockBBox[g + 3] || blockBBox[g] > hx || blockBBox[g + 2] <= qx) continue;

        // ensure the walk's exclusive bound is live so we don't overrun into other blocks
        Node* stop = liveBlockStop(b);

        p = liveBlockHead(b);
        do {
            if (p->prev->next == p) { // skip nodes removed by filterPoints (stale in the index)
                if (equals(hole, p->next)) return p->next;
                if (hy <= p->y && hy >= p->next->y && p->next->y != p->y) {
                    const double x = p->x + (hy - p->y) * (p->next->x - p->x) / (p->next->y - p->y);
                    if (x <= hx && x > qx) {
                        qx = x;
                        m = p->x < p->next->x ? p : p->next;
                        if (x == hx) return m; // hole touches outer segment; pick leftmost endpoint
                    }
                }
            }
            p = p->next;
        } while (p != stop);
    }

    if (!m) return nullptr;

    // look for points inside the triangle of hole point, segment intersection and endpoint;
    // if there are no points found, we have a valid connection;
    // otherwise choose the point of the minimum angle with the ray as connection point

    const double mx = m->x;
    const double my = m->y;
    const double tminY = std::min(hy, my); // the triangle's y span; x span is [mx, hx]
    const double tmaxY = std::max(hy, my);
    double tanMin = std::numeric_limits<double>::max();

    // scan the same blocks; skip any whose bbox can't overlap the triangle's [mx,hx]x[tminY,tmaxY] box
    for (std::size_t b = 0, g = 0; b < numBlocks; b++, g += 4) {
        if (blockBBox[g + 2] < mx || blockBBox[g] > hx || blockBBox[g + 3] < tminY || blockBBox[g + 1] > tmaxY)
            continue;

        Node* stop = liveBlockStop(b);

        p = liveBlockHead(b);
        do {
            if (p->prev->next == p && hx >= p->x && p->x >= mx && hx != p->x && // skip dead nodes
                pointInTriangle(hy < my ? hx : qx, hy, mx, my, hy < my ? qx : hx, hy, p->x, p->y)) {
                const double tanCur = std::abs(hy - p->y) / (hx - p->x); // tangential

                // if hole point sits on p's horizontal edge (T-junction touch): the bridge runs
                // along that edge — locallyInside rejects it as collinear, but it's valid
                if ((locallyInside(p, hole) || (p->y == hy && p->next->y == hy && p->next->x > hx)) &&
                    (tanCur < tanMin ||
                     (tanCur == tanMin && (p->x > m->x || (p->x == m->x && sectorContainsSector(m, p)))))) {
                    m = p;
                    tanMin = tanCur;
                }
            }

            p = p->next;
        } while (p != stop);
    }

    return m;
}

// whether sector in vertex m contains sector in vertex p in the same coordinates
template <typename N>
bool Earcut<N>::sectorContainsSector(const Node* m, const Node* p) {
    return area(m->prev, m, p->prev) < 0 && area(p->next, m, m->next) < 0;
}

// interlink polygon nodes in z-order: collect into an array, sort by z, relink
template <typename N>
void Earcut<N>::indexCurve(Node* start) {
    assert(start);
    Node* p = start;

    sortArr.clear();
    do {
        // always (re)compute: z may still hold a block index left over from eliminateHoles
        p->z = zOrder(p->x, p->y);
        sortArr.push_back(p);
        p = p->next;
    } while (p != start);

    const std::size_t n = sortArr.size();
    sortNodes(n);

    Node* prev = nullptr;
    for (std::size_t i = 0; i < n; i++) {
        Node* node = sortArr[i];
        node->prevZ = prev;
        if (prev) prev->nextZ = node;
        prev = node;
    }
    prev->nextZ = nullptr;
}

// sort the first n nodes of sortArr by z, in place: insertion sort for small n (cheaper
// than histogram setup), else LSD radix in four 8-bit passes (covering z's 30 bits)
template <typename N>
void Earcut<N>::sortNodes(std::size_t n) {
    if (n <= 32) {
        for (std::size_t i = 1; i < n; i++) {
            Node* node = sortArr[i];
            const int32_t z = node->z;
            std::size_t j = i;
            while (j > 0 && sortArr[j - 1]->z > z) {
                sortArr[j] = sortArr[j - 1];
                j--;
            }
            sortArr[j] = node;
        }
        return;
    }

    if (zArr.size() < n) {
        zArr.resize(n);
        zBuf.resize(n);
        sortBuf.resize(n);
    }
    for (std::size_t i = 0; i < n; i++) zArr[i] = static_cast<uint32_t>(sortArr[i]->z);

    // even pass count lands the sorted result back in sortArr
    radixPass(n, sortArr.data(), zArr.data(), sortBuf.data(), zBuf.data(), 0);
    radixPass(n, sortBuf.data(), zBuf.data(), sortArr.data(), zArr.data(), 8);
    radixPass(n, sortArr.data(), zArr.data(), sortBuf.data(), zBuf.data(), 16);
    radixPass(n, sortBuf.data(), zBuf.data(), sortArr.data(), zArr.data(), 24);
}

// one LSD radix pass: stably scatter the first n nodes (and their z) from src to dst,
// bucketed by the 8-bit digit of z at the given bit shift
template <typename N>
void Earcut<N>::radixPass(std::size_t n, Node** src, const uint32_t* srcZ, Node** dst, uint32_t* dstZ, uint32_t shift) {
    counts.fill(0);
    for (std::size_t i = 0; i < n; i++) counts[(srcZ[i] >> shift) & 0xff]++;
    // turn per-bucket counts into start offsets (prefix sum)
    uint32_t sum = 0;
    for (std::size_t b = 0; b < 256; b++) {
        const uint32_t c = counts[b];
        counts[b] = sum;
        sum += c;
    }
    for (std::size_t i = 0; i < n; i++) {
        const uint32_t z = srcZ[i];
        const uint32_t pos = counts[(z >> shift) & 0xff]++;
        dst[pos] = src[i];
        dstZ[pos] = z;
    }
}

// z-order of a Vertex given coords and size of the data bounding box
template <typename N>
int32_t Earcut<N>::zOrder(const double x_, const double y_) {
    // coords are transformed into non-negative 15-bit integer range
    int32_t x = static_cast<int32_t>((x_ - minX) * inv_size);
    int32_t y = static_cast<int32_t>((y_ - minY) * inv_size);

    x = (x | (x << 8)) & 0x00FF00FF;
    x = (x | (x << 4)) & 0x0F0F0F0F;
    x = (x | (x << 2)) & 0x33333333;
    x = (x | (x << 1)) & 0x55555555;

    y = (y | (y << 8)) & 0x00FF00FF;
    y = (y | (y << 4)) & 0x0F0F0F0F;
    y = (y | (y << 2)) & 0x33333333;
    y = (y | (y << 1)) & 0x55555555;

    return x | (y << 1);
}

// find the leftmost node of a polygon ring
template <typename N>
typename Earcut<N>::Node* Earcut<N>::getLeftmost(Node* start) {
    Node* p = start;
    Node* leftmost = start;
    do {
        if (p->x < leftmost->x || (p->x == leftmost->x && p->y < leftmost->y)) leftmost = p;
        p = p->next;
    } while (p != start);

    return leftmost;
}

// check if a point lies within a convex triangle
template <typename N>
bool Earcut<N>::pointInTriangle(
    double ax, double ay, double bx, double by, double cx, double cy, double px, double py) const {
    return (cx - px) * (ay - py) >= (ax - px) * (cy - py) && (ax - px) * (by - py) >= (bx - px) * (ay - py) &&
           (bx - px) * (cy - py) >= (cx - px) * (by - py);
}

// check if a diagonal between two polygon nodes is valid (lies in polygon interior)
template <typename N>
bool Earcut<N>::isValidDiagonal(Node* a, Node* b) {
    const bool zeroLength =
        equals(a, b) && area(a->prev, a, a->next) > 0 && area(b->prev, b, b->next) > 0; // degenerate case
    return a->next->i != b->i &&
           (zeroLength ||
            (locallyInside(a, b) && locallyInside(b, a) &&                         // locally visible
             (area(a->prev, a, b->prev) != 0.0 || area(a, b->prev, b) != 0.0))) && // no opposite-facing sectors
           !intersectsPolygon(a, b) &&
           (zeroLength || middleInside(a, b)); // doesn't intersect other edges, diagonal inside polygon
}

// signed area of a triangle
template <typename N>
double Earcut<N>::area(const Node* p, const Node* q, const Node* r) const {
    return (q->y - p->y) * (r->x - q->x) - (q->x - p->x) * (r->y - q->y);
}

// check if two points are equal
template <typename N>
bool Earcut<N>::equals(const Node* p1, const Node* p2) {
    return p1->x == p2->x && p1->y == p2->y;
}

// check if two segments intersect; by default includes collinear boundary touches
template <typename N>
bool Earcut<N>::intersects(const Node* p1, const Node* q1, const Node* p2, const Node* q2, bool includeBoundary) {
    const double o1 = area(p1, q1, p2);
    const double o2 = area(p1, q1, q2);
    const double o3 = area(p2, q2, p1);
    const double o4 = area(p2, q2, q1);

    if (((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) && ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))) return true;

    if (!includeBoundary) return false;

    if (o1 == 0 && onSegment(p1, p2, q1)) return true; // p1, q1 and p2 are collinear and p2 lies on p1q1
    if (o2 == 0 && onSegment(p1, q2, q1)) return true; // p1, q1 and q2 are collinear and q2 lies on p1q1
    if (o3 == 0 && onSegment(p2, p1, q2)) return true; // p2, q2 and p1 are collinear and p1 lies on p2q2
    if (o4 == 0 && onSegment(p2, q1, q2)) return true; // p2, q2 and q1 are collinear and q1 lies on p2q2

    return false;
}

// for collinear points p, q, r, check if point q lies on segment pr
template <typename N>
bool Earcut<N>::onSegment(const Node* p, const Node* q, const Node* r) {
    return q->x <= std::max<double>(p->x, r->x) && q->x >= std::min<double>(p->x, r->x) &&
           q->y <= std::max<double>(p->y, r->y) && q->y >= std::min<double>(p->y, r->y);
}

// check if a polygon diagonal intersects any polygon segments
template <typename N>
bool Earcut<N>::intersectsPolygon(const Node* a, const Node* b) {
    // diagonal bbox; an edge whose bbox can't overlap it can't intersect it, so
    // skip the orientation test for those (the common case — the diagonal is short)
    const double diagMinX = std::min(a->x, b->x);
    const double diagMaxX = std::max(a->x, b->x);
    const double diagMinY = std::min(a->y, b->y);
    const double diagMaxY = std::max(a->y, b->y);

    const Node* p = a;
    do {
        const Node* n = p->next;
        if ((p->x > diagMaxX && n->x > diagMaxX) || (p->x < diagMinX && n->x < diagMinX) ||
            (p->y > diagMaxY && n->y > diagMaxY) || (p->y < diagMinY && n->y < diagMinY)) {
            p = n;
            continue;
        }
        if (p->i != a->i && n->i != a->i && p->i != b->i && n->i != b->i && intersects(p, n, a, b)) return true;
        p = n;
    } while (p != a);

    return false;
}

// check if a polygon diagonal is locally inside the polygon
template <typename N>
bool Earcut<N>::locallyInside(const Node* a, const Node* b) {
    return area(a->prev, a, a->next) < 0 ? area(a, b, a->next) >= 0 && area(a, a->prev, b) >= 0
                                         : area(a, b, a->prev) < 0 || area(a, a->next, b) < 0;
}

// check if the middle Vertex of a polygon diagonal is inside the polygon
template <typename N>
bool Earcut<N>::middleInside(const Node* a, const Node* b) {
    const Node* p = a;
    bool inside = false;
    const double px = (a->x + b->x) / 2;
    const double py = (a->y + b->y) / 2;
    do {
        const Node* n = p->next;
        if (((p->y > py) != (n->y > py)) && (px < (n->x - p->x) * (py - p->y) / (n->y - p->y) + p->x)) inside = !inside;
        p = n;
    } while (p != a);

    return inside;
}

// link two polygon vertices with a bridge; if the vertices belong to the same ring, it splits
// polygon into two; if one belongs to the outer ring and another to a hole, it merges it into a
// single ring
template <typename N>
typename Earcut<N>::Node* Earcut<N>::splitPolygon(Node* a, Node* b) {
    Node* a2 = nodes->construct(a->i, a->x, a->y);
    Node* b2 = nodes->construct(b->i, b->x, b->y);
    Node* an = a->next;
    Node* bp = b->prev;

    a->next = b;
    b->prev = a;

    a2->next = an;
    an->prev = a2;

    b2->next = a2;
    a2->prev = b2;

    bp->next = b2;
    b2->prev = bp;

    return b2;
}

// create a node and util::optionally link it with previous one (in a circular doubly linked list)
template <typename N>
template <typename Point>
typename Earcut<N>::Node* Earcut<N>::insertNode(std::size_t i, const Point& pt, Node* last) {
    Node* p = nodes->construct(static_cast<N>(i), util::nth<0, Point>::get(pt), util::nth<1, Point>::get(pt));

    if (!last) {
        p->prev = p;
        p->next = p;

    } else {
        assert(last);
        p->next = last->next;
        p->prev = last;
        last->next->prev = p;
        last->next = p;
    }
    return p;
}

template <typename N>
void Earcut<N>::removeNode(Node* p) {
    p->next->prev = p->prev;
    p->prev->next = p->next;

    if (p->prevZ) p->prevZ->nextZ = p->nextZ;
    if (p->nextZ) p->nextZ->prevZ = p->prevZ;

    // keep the hole-bridge index's block bboxes covering the healed prev->next edge
    if (indexActive) growBlock(p->prev, p->next);
}
} // namespace detail

template <typename N = uint32_t, typename Polygon>
std::vector<N> earcut(const Polygon& poly) {
    mapbox::detail::Earcut<N> earcut;
    earcut(poly);
    return std::move(earcut.indices);
}
} // namespace mapbox
