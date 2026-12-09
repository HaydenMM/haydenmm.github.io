---
layout: default
title: Blog
permalink: /blog/
---

# Blog

{% for post in site.posts %}
<div class="paper">
  <div>
    <h2><a href="{{ post.url | relative_url }}">{{ post.title }}</a></h2>
    <p class="authors">{{ post.date | date: "%b %-d, %Y" }}</p>
    {% if post.excerpt %}<p>{{ post.excerpt | strip_html | truncatewords: 40 }}</p>{% endif %}
  </div>
</div>
{% endfor %}
