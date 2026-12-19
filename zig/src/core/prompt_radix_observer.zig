/// Publish the store census only after a mutation path has completed.
pub fn noteChange(store: anytype) void {
    if (store.observer) |observer| observer.call(observer.ctx, store);
}
