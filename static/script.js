document.addEventListener("DOMContentLoaded", function(){
  const flashes = document.querySelectorAll(".flash");
  if(!flashes) return;
  flashes.forEach(f => {
    setTimeout(()=> {
      f.style.transition = "opacity 300ms ease, transform 300ms ease";
      f.style.opacity = "0";
      f.style.transform = "translateY(-8px)";
      setTimeout(()=> f.remove(), 350);
    }, 4500); // 4.5s visible
  });
});
