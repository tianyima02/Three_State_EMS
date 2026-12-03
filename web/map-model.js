/* Pygbag passes deployment preferences and current estimates to the numerical module. */
(() => {
    const url = new URL("map-model.wasm", document.currentScript.src);
    url.search = new URL(document.currentScript.src).search;
    window.stPaulModelStatus = "loading";

    function connect(model) {
        const tracts = model.tract_count();
        const base = Number(model.__heap_base.value);
        const preferences = [];
        let loadedOrder = null;

        function reserve(end) {
            const missing = end - model.memory.buffer.byteLength;
            if (missing > 0) model.memory.grow(Math.ceil(missing / 65536));
            return model.memory.buffer;
        }

        function copyInputs(values) {
            const input = new Float64Array(reserve(base + values.length * 8), base, values.length);
            loadedOrder = null;
            input.set(values);
            return input;
        }

        return {
            offeredLoads() {
                return JSON.stringify([model.offered_load(0), model.offered_load(1)]);
            },

            travelTimes(encoded) {
                const times = copyInputs(JSON.parse(encoded));
                model.travel_times(times.length, base);
                return JSON.stringify(Array.from(times));
            },

            responseTimes(service, encoded) {
                const times = copyInputs(JSON.parse(encoded));
                model.response_times(service, times.length, base);
                return JSON.stringify(Array.from(times));
            },

            prepare(service, encoded) {
                const rows = JSON.parse(encoded);
                const n = rows[0].length;
                if (!n || rows.length !== tracts || rows.some(row => row.length !== n)) {
                    throw new Error("Dispatch preferences do not match the map.");
                }
                preferences[service] = {n, order: Uint32Array.from(rows.flat())};
            },

            dispatchValues(service, encoded, lambda, mu) {
                const {n, order} = preferences[service];
                const [busy, q] = JSON.parse(encoded);
                const busyAt = Math.ceil((base + order.byteLength) / 8) * 8;
                const qAt = busyAt + n * 8;
                const valuesAt = qAt + n * 8;
                const rankAt = valuesAt + n * 8;
                const buffer = reserve(rankAt + n * 8);
                if (order !== loadedOrder) {
                    new Uint32Array(buffer, base, order.length).set(order);
                    loadedOrder = order;
                }
                new Float64Array(buffer, busyAt, n).set(busy);
                new Float64Array(buffer, qAt, n).set(q);
                model.dispatch_values(service, n, base, busyAt, qAt, lambda, mu, valuesAt, rankAt);
                return JSON.stringify(Array.from(new Float64Array(buffer, valuesAt, n)));
            },

            meanResponse(service, encoded) {
                const times = JSON.parse(encoded);
                if (times.length !== tracts) throw new Error("Expected one response time per tract.");
                copyInputs(times);
                return model.mean_response(service, base);
            }
        };
    }

    async function load() {
        const response = await fetch(url);
        if (!response.ok) throw new Error(`Map model HTTP ${response.status}`);
        const {instance} = await WebAssembly.instantiate(await response.arrayBuffer());
        window.stPaulModel = connect(instance.exports);
        window.stPaulModelStatus = "ready";
    }
    load().catch(error => { window.stPaulModelStatus = error.message; });
})();
