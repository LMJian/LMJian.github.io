# frozen_string_literal: true

require "open3"

Jekyll::Hooks.register :posts, :post_init do |post|
  next if post.data["last_modified_at"]

  # The first commit publishes the post. Only a second commit makes it an update.
  history, status = Open3.capture2(
    "git", "log", "-2", "--format=%ad", "--date=iso", "--", post.path,
    chdir: post.site.source
  )
  next unless status.success?

  dates = history.lines(chomp: true)
  post.data["last_modified_at"] = dates.first if dates.size == 2
end
